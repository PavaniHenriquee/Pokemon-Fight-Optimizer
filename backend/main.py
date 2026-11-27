"""
FastAPI backend — runs MCTS in a background thread and streams the tree.

Start from the project root:
    uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations
import os
import sys
import threading
import asyncio
import functools
import random
import json
import time
import traceback
import warnings
from contextlib import asynccontextmanager
from typing import Literal, Optional, cast
from pydantic import BaseModel, Field
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from Models.idx_const import Pok, POK_LEN, Move, MOVE_STRIDE, WORTH_CAP, DEFAULT_WORTH
from Models.helper import ActionType
from Engine.engine_helper import SPITE_PP
from SearchEngine.models import (
    GameState, Node, reconstruct_battle_array, real_position, foe_pp_along_path, opp_turns,
    OPP_SWITCHED, bench_max_hp, APP_PUCT_C, APP_PRIOR_EVEN,
)
from SearchEngine.my_mcts import (
    _select_expand, _select_expand_puct, _evaluate_leaf, _policy_leaf, _backprop, find_best_terminal_node,
    mcts_loop,
)
from SearchEngine.helper import SettledPick, prune_dominated, _truncate_subtree
from Utils.jit import njit
from Utils.memory import physical_memory
from Utils.build import build_battle, MY_FRIENDSHIP
from SearchEngine.worth import (
    worth as compute_worth_values, fight_list, D_REF_NET as WORTH_D_REF, NET_ITERATIONS as WORTH_ITERATIONS,
)
from SearchEngine.party import best_party as pick_best_party, members_of
from NeuralNetwork.scenarios import TRAINERS as SCENARIO_TRAINERS, SPLIT_TOP, base_form
from NeuralNetwork.inference import Net, pack, pack_policy
from NeuralNetwork.weights import load as load_weights
from Utils.loader import natures
from Utils.exp_tables import EXP_TABLE
from DataBase.loader import pkDB, moveDB, abDB, itemDB
from DataBase.PkDB import PokemonName, PokIdToName, sprite_id
from DataBase.MoveDB import MoveName
from DataBase.support import trainer_lacks
from .serializer import (   # relative import within the backend package
    serialize_node, opp_move_label, battle_sprite, _extract_moves,
)

# Put project root on path so Models/Engine/etc. are importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


_DEFAULT_IVS = {
    "HP": 31, "Attack": 31, "Defense": 31,
    "Special Attack": 31, "Special Defense": 31, "Speed": 31,
}


def _box_path() -> str:
    """UserData/box.json, or PBO_BOX_PATH (the Electron app keeps the box in %APPDATA%)"""
    return os.environ.get("PBO_BOX_PATH") or os.path.join(_ROOT, "UserData", "box.json")


_BOX_PATH = _box_path()


def _nuzlocke_path() -> str:
    """UserData/nuzlocke.json, or PBO_NUZLOCKE_PATH (the Electron app keeps it in %APPDATA%)"""
    return os.environ.get("PBO_NUZLOCKE_PATH") or os.path.join(_ROOT, "UserData", "nuzlocke.json")


_NUZLOCKE_PATH = _nuzlocke_path()


def _log_dir() -> str:
    """logs/ in the repo, or PBO_LOG_DIR (the Electron app's logs folder in %APPDATA%)"""
    return os.environ.get("PBO_LOG_DIR") or os.path.join(_ROOT, "logs")


_LOG_DIR = _log_dir()
# Each search's start and seed, so one that hung can be replayed (backend/replay_search.py). A
# backend start moves the last one to PREV_SEARCH, like Electron's backend.log to backend.prev.log
LAST_SEARCH = "last_search.npz"
PREV_SEARCH = "prev_search.npz"

# The network for the search's leaves (NN_PLAN Step 9), Step 8's best with Step 10's policy head. Another
# model ships by copying its value.npz here under its name and changing APP_MODEL. Without a head the search
# uses its values alone
APP_MODEL = "loop_gen3_policy"
APP_WEIGHTS = os.path.join(_ROOT, "NeuralNetwork", "data", f"{APP_MODEL}.npz")

@njit
def _seed_numba(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _seed_search() -> None:
    """Seeds every RNG with PBO_SEED when it's set (dev.bat sets it, so dev runs repeat). The
    installed app doesn't set it, so its searches are random."""
    seed = os.environ.get("PBO_SEED")
    if seed:
        random.seed(int(seed))
        np.random.seed(int(seed))
        _seed_numba(int(seed))


def _search_seed() -> int:
    """A search's seed: PBO_SEED when it's set, else a random one, recorded so the search replays"""
    seed = os.environ.get("PBO_SEED")
    return int(seed) if seed else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    _seed_numba(seed)


# ─── app setup ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Compile the engine in the background at startup, unless JIT is off (pytest)"""
    global _warmup_running  #pylint:disable=W0603
    _keep_prev_search()
    if os.environ.get("NUMBA_DISABLE_JIT") != "1":
        _warmup_running = True
        threading.Thread(target=_warm_up, daemon=True).start()
    if os.environ.get("PBO_EXIT_WITH_PARENT") == "1" and sys.stdin is not None:
        threading.Thread(target=_exit_when_parent_closes, args=(sys.stdin.fileno(),), daemon=True).start()
    yield


def _keep_prev_search() -> None:
    """The last backend's last search becomes PREV_SEARCH, so a restart after a hang keeps it"""
    last = os.path.join(_LOG_DIR, LAST_SEARCH)
    try:
        if os.path.exists(last):
            os.replace(last, os.path.join(_LOG_DIR, PREV_SEARCH))
    except OSError:
        traceback.print_exc()


def _exit_when_parent_closes(fd: int) -> None:
    """Electron starts the backend with a stdin pipe that closes when Electron exits, crash
    included, so the backend never outlives the app. Reads the raw fd: a thread blocked in
    sys.stdin's buffered reader holds its lock and crashes the interpreter's shutdown."""
    try:
        while os.read(fd, 1024):
            pass
    except (OSError, ValueError):
        pass
    os._exit(0)


app = FastAPI(title="Pokemon MCTS Visualiser", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # fine for local dev
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── shared state ────────────────────────────────────────────────────────────
class Session:
    """Everything that belongs to one MCTS run."""
    def __init__(self, root: Node, battle_array: np.ndarray, max_iterations: int | None = None):
        self.root = root
        self.battle_array = battle_array
        self.max_iterations = max_iterations  # None: no cap, the stop rule or the memory ends it
        self.iterations = 0
        self.running = True
        self.stopped_by: str | None = None  # "converged" or "memory", None for Stop and a cap
        self.settled = False  # the pick and its value stopped changing (SettledPick), the search goes on
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.seed = _search_seed()
        self.net = None  # NeuralNetwork/inference.Net for the leaves, None: rollouts (NN_PLAN Step 9 sets it)


_session: Session | None = None
_warmup_running = False  # True while the startup warm-up compiles / loads the engine


def _load_net(path: str) -> tuple | None:
    """(w, dims, policy) of a weights file, policy None without a policy head, or None with the reason in the
    log: a missing, broken or mismatched file leaves the search on rollouts. A file made before an engine
    change still loads, its warning logged"""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = load_weights(path)
            loaded = *pack(model), pack_policy(model)
    except Exception as exc:  # missing, not a weights file, or made for another layout or encoder
        print(f"[network] {path} not loaded, the search uses rollouts: {type(exc).__name__}: {exc}")
        return None
    for warning in caught:
        print(f"[network] {warning.message}")
    print(f"[network] {os.path.basename(path)} loaded{'' if loaded[2] else ', no policy head'}")
    return loaded


@functools.lru_cache(maxsize=1)
def _app_net() -> tuple | None:
    """The app's network, loaded once by the warm-up or the first search (folding it runs njit code, so
    not at import)"""
    return _load_net(APP_WEIGHTS)


_net_lock = threading.Lock()  # the warm-up and the first search can ask for the network at once


def _search_net() -> Net | None:
    """A Net of its own for one search, since its buffers are scratch and the warm-up's search can still be
    running when the first real one starts. None: rollouts"""
    with _net_lock:
        loaded = _app_net()
    if loaded is None:
        return None
    w, dims, policy = loaded
    return Net(w, dims, APP_WEIGHTS, policy)


class WorthJob:
    """One worth computation (WORTH_PLAN.md Step 4), in its own thread while no search runs"""
    def __init__(self, job_id: int, names: list[str]):
        self.id = job_id
        self.names = names  # party order, the result is keyed by name
        self.done = 0
        self.total = 0
        self.running = True
        self.result: dict | None = None  # {name: {"worth", "now", "later"}}
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def status(self) -> dict:
        """What the websocket sends"""
        return {"id": self.id, "running": self.running, "done": self.done, "total": self.total,
                "result": self.result, "error": self.error}


_worth_job: WorthJob | None = None


class PartyJob:
    """One best-party pick (docs/PARTY_PLAN.md Step 4), in its own thread while no search runs"""
    def __init__(self, job_id: int, trainer: str):
        self.id = job_id
        self.trainer = trainer
        self.stage: str | None = None  # the picker's stage, "warm-up" while the engine still compiles
        self.done = 0
        self.total = 0
        self.running = True
        self.result: dict | None = None  # SearchEngine.party.best_party's
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def status(self) -> dict:
        """What the websocket sends"""
        return {"id": self.id, "trainer": self.trainer, "running": self.running, "stage": self.stage,
                "done": self.done, "total": self.total, "result": self.result, "error": self.error}


_party_job: PartyJob | None = None

# ─── battle builder ──────────────────────────────────────────────────────────

class BoxEntry(BaseModel):
    """Persisted Pokémon in the player's box."""
    id: str
    name: str
    gender: Optional[str] = "Male"
    nature: str = "Hardy"
    ability: str = ""
    level: int = 5
    moves: list[str] = Field(default_factory=list)
    ivs: dict = Field(default_factory=lambda: dict(_DEFAULT_IVS))
    item: Optional[str] = None
    friendship: int = MY_FRIENDSHIP  # for Return and Frustration
    exp: Optional[int] = None  # total exp, None: unknown, it doesn't level up in a search
    dead: bool = False  # in the death box: can't join the party, still counts for the species clause


class NuzlockeEncounter(BaseModel):
    """What happened at one location of a run. The box matches it by evolution line."""
    species: str = ""
    status: Literal["caught", "missed", "dead"] = "caught"


class NuzlockeRun(BaseModel):
    """Persisted Nuzlocke run. A location with no entry is still open."""
    player: Literal["", "Male", "Female"] = ""
    starter: NuzlockeEncounter = Field(default_factory=NuzlockeEncounter)  # no species until chosen
    encounters: dict[str, NuzlockeEncounter] = Field(default_factory=dict)
    last_trainer: str = ""  # the trainer picked last in Setup, empty until one is
    items: list[str] = Field(default_factory=list)  # ItemLocationDB ids picked up, on the Items tab
    bag: dict[str, int] = Field(default_factory=dict)  # item -> how many I own, on the Bag tab


class PokemonConfig(BaseModel):
    """
    Readable frontend data for Pokemon Entry
    """
    name: str
    gender: Optional[str] = "Male"
    level: int = 5
    ability: str
    nature: str = "Hardy"
    moves: list[str]  # empty strings filtered out before building
    ivs: Optional[dict] = None
    item: Optional[str] = None
    friendship: Optional[int] = None  # None: mine MY_FRIENDSHIP, a trainer's its species' base one
    exp: Optional[int] = None  # total exp, None: unknown (and every trainer's), it doesn't level up
    # The price of its death (WORTH_PLAN.md), mine only. None: DEFAULT_WORTH. Not saved in the box
    worth: Optional[int] = Field(default=None, ge=0, le=WORTH_CAP)

class BattleConfig(BaseModel):
    """
    Readable frontend data for Both teams
    """
    my_team: list[PokemonConfig]
    opp_team: list[PokemonConfig]
    iterations: Optional[int] = None  # a cap, the app sends none
    trainer_items: list[str] = Field(default_factory=list)
    terrain: str = "plain"


def _find_node(root: Node, target_id: str) -> Node | None:
    """Iterative BFS — safe on deep trees, no recursion limit risk."""
    from collections import deque
    q = deque([root])
    while q:
        node = q.popleft()
        if str(id(node)) == target_id:
            return node
        for children in node.children.values():
            q.extend(children)
    return None


class PathStep(BaseModel):
    """One click on the way to the node Continue starts from"""
    node_id:  str
    opp_move: Optional[str] = None     # the label of the row it was picked under


def _clicked_path(root: Node, steps: list[PathStep], battle_array: np.ndarray) -> list[tuple] | None:
    """
    The clicks as real_position wants them: (parent, action, node, what the foe did). A row can be
    several packed values when the PP paid differs, the most seen one counts. None if a node isn't in
    the tree anymore
    """
    path = []
    parent = root
    for step in steps:
        found = next(
            ((action, child) for action, children in parent.children.items() for child in children
             if str(id(child)) == step.node_id),
            None,
        )
        if found is None:
            return None
        action, node = found
        seen = node.opp_moves.copy()
        picked = {
            did: n for did, n in seen.items() if opp_move_label(did, battle_array) == step.opp_move
        } or seen
        path.append((parent, action, node, max(picked, key=picked.get) if picked else None))
        parent = node
    return path


class ContinueConfig(BaseModel):
    """
    Continue config
    """
    node_id:       str
    iterations:    Optional[int] = None   # a cap, the app sends none
    my_active_hp:  Optional[int] = None   # None: the node's (and when phase == DEATH)
    opp_active_hp: Optional[int] = None   # None: the node's
    bench_hps:     dict[int, int] = Field(default_factory=dict)  # slot_index → hp, the node's if left out
    path:          list[PathStep] = Field(default_factory=list)  # root → node, what the foe really did
    # "foe party slot:move slot" → PP. Empty: spite_rows' guess
    opp_pp:        dict[str, int] = Field(default_factory=dict)


class SpitePpQuery(BaseModel):
    """The node Continue starts from and the clicks on the way, for the moves a Spite may have cut"""
    node_id: str
    path:    list[PathStep] = Field(default_factory=list)


def _spite_steps(path: list[tuple]) -> list[tuple[int, int]]:
    """
    (foe party slot, the slot Spite most likely hit or -1) for each step of the path where I used
    Spite. The likely one is the move the foe used that turn, else its last move before it. A foe
    that switched first leaves the one it sent, the node's
    """
    steps = []
    for parent, action, node, did in path:
        snap = parent.snapshot
        if int(action[0]) != ActionType.MOVE or int(action[1]) >= 4 or snap.my_active < 0:
            continue
        move_id = int(snap.my_slice[Pok.MOVE1_ID + int(action[1]) * MOVE_STRIDE + Move.ID])
        if move_id != MoveName.SPITE:
            continue
        turns = opp_turns(did or 0)
        foe, what = (turns[0][0], turns[0][1]) if turns else (snap.opp_active, 0)
        if what == OPP_SWITCHED:
            foe = node.snapshot.opp_active
        guess = what - 1 if 1 <= what <= 4 else -1
        if guess < 0 and foe == snap.opp_active:
            last = int(snap.opp_slice[Pok.LAST_MOVE_ID])
            for m in range(4):
                if last and int(snap.opp_slice[Pok.MOVE1_ID + m * MOVE_STRIDE + Move.ID]) == last:
                    guess = m
        steps.append((foe, guess))
    return steps


def spite_rows(initial: np.ndarray, path: list[tuple]) -> list[dict]:
    """
    The foe's moves a Spite of mine along the path may have cut, for Continue to ask about. Per
    Pokemon hit, its moves with the PP the path's arithmetic gives, minus Spite's 4 on the move it
    most likely hit. Empty when I never used Spite
    """
    steps = _spite_steps(path)
    if not steps:
        return []
    pp = initial.copy()
    foe_pp_along_path(pp, initial, [step[3] for step in path])
    for foe, guess in steps:
        if guess >= 0:
            idx = (foe + 6) * POK_LEN + Pok.MOVE1_ID + guess * MOVE_STRIDE + Move.PP
            pp[idx] -= min(SPITE_PP, int(pp[idx]))
    rows = []
    for foe in dict.fromkeys(foe for foe, _ in steps):
        pok = pp[(foe + 6) * POK_LEN:(foe + 7) * POK_LEN]
        rows.append({
            "slot":   foe,
            "pok_id": sprite_id(int(pok[Pok.ID])),
            "name":   PokIdToName.get(int(pok[Pok.ID]), "?").capitalize(),
            "moves":  [
                {"move_slot": m, "name": mv["name"], "pp": mv["pp"], "max_pp": mv["max_pp"]}
                for m, mv in enumerate(_extract_moves(pok))
            ],
        })
    return rows


@app.get("/pokemon-data")
async def get_pokemon_data() -> dict:
    """Everything the team builder needs to populate its dropdowns."""

    def _to_enum_key(name: str) -> str:
        """Transform a pkDB display name to its PokemonName attribute key."""
        return (name.upper()
                .replace(" ", "_")
                .replace(".", "")
                .replace("'", "")
                .replace("-", "_")
                .replace("\u2640", "_F")   # ♀
                .replace("\u2642", "_M"))  # ♂

    name_to_id: dict[str, int] = {}
    base_stats: dict[str, dict] = {}
    for pk_name in pkDB.keys():
        pk_id = getattr(PokemonName, _to_enum_key(pk_name), None)
        if pk_id is not None:
            name_to_id[pk_name] = sprite_id(pk_id)
        base_stats[pk_name] = pkDB[pk_name].get("base stats", {})

    # Struggle is the engine's fallback at 0 PP, nothing can learn it
    pickable = {name: m for name, m in moveDB.items() if name != "Struggle"}

    return {
        "pokemon":   sorted(pkDB.keys()),
        "moves":     sorted(pickable.keys()),
        "natures":   sorted(natures.keys()),
        "abilities": sorted(abDB.keys()),
        "items":     sorted(itemDB.keys()),
        "nameToId":  name_to_id,
        "baseStats": base_stats,
        "natureMultipliers": natures,
        "moveInfo": {
            name: {
                "type":     m.get("type", ""),
                "category": m.get("category", ""),
                "power":    m.get("power", 0),
                "accuracy": m.get("accuracy"),
                "pp":       m.get("pp"),
            }
            for name, m in pickable.items()
        },
        "pokemonTypes": {name: list(pkDB[name].get("type", [])) for name in pkDB},
        # PkDB lists a species with one ability twice
        "pokemonAbilities": {name: list(dict.fromkeys(pkDB[name].get("abilities", []))) for name in pkDB},
        "learnsets": {name: pkDB[name].get("learnset", []) for name in pkDB},
        "genderless": [name for name in pkDB if pkDB[name].get("genderless")],
        # For the box's "To next Lv.": each species' row of expTable, the exp a level starts at
        "growth": {name: pkDB[name]["growth"] for name in pkDB},
        "expTable": EXP_TABLE.tolist(),
        # What Natural Gift becomes with each berry held (the two ItemDB fields the engine reads)
        "naturalGift": {
            name: {"type": it["natural_gift_type"], "power": it["natural_gift_power"]}
            for name, it in itemDB.items() if it.get("natural_gift_power")
        },
    }

# ─── MCTS worker ─────────────────────────────────────────────────────────────

# Iterations between two prunes and stop checks
CHECK_EVERY = 2500
# The stop rule: the most visited path ends in a finished battle with this many visits
CONVERGED_VISITS = 30_000
# A search stops once the machine's free memory is under this share of its total
MEMORY_RESERVE = 0.2


def _memory_low() -> bool:
    """The machine's free memory is under MEMORY_RESERVE of its total (never where it can't be read)"""
    memory = physical_memory()
    return memory is not None and memory[0] < MEMORY_RESERVE * memory[1]


def _mcts_worker(session: Session, root_state: GameState) -> None:
    try:
        _seed_all(session.seed)
        root = session.root
        policy = session.net is not None and session.net.policy is not None
        pick = SettledPick(CHECK_EVERY) if policy else None  # only measured with the policy

        for i in range(sys.maxsize if session.max_iterations is None else session.max_iterations):
            if session.stop_event.is_set():
                break

            state = root_state.clone()
            if policy:
                state, path, actions = _select_expand_puct(state, root, APP_PUCT_C, APP_PRIOR_EVEN)
                value, win, dead = _policy_leaf(state, session.net, path[-1])
            else:
                state, path, actions = _select_expand(state, root)
                value, win, dead = _evaluate_leaf(state, session.net)
            _backprop(path, actions, value, win, dead)
            session.iterations = i + 1

            if i % CHECK_EVERY == 0 and i > 0:
                terminal_node, _, _ = find_best_terminal_node(root)
                _ = prune_dominated(root)
                if pick is not None:
                    session.settled = pick.check(root)
                if terminal_node.snapshot.terminal and terminal_node.visits >= CONVERGED_VISITS:
                    session.stopped_by = "converged"
                    print(f"[MCTS] converged at {i:,} iterations")
                    break
                if _memory_low():
                    session.stopped_by = "memory"
                    print(f"[MCTS] memory limit at {i:,} iterations")
                    break
    except Exception:
        session.error = traceback.format_exc()
        traceback.print_exc()
    finally:
        session.running = False
        print(f"[MCTS] done — {session.iterations:,} iterations")


def _record_search(session: Session) -> None:
    """Saves the search's start position, seed and cap to LAST_SEARCH. A failed write doesn't stop it"""
    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
        np.savez(
            os.path.join(_LOG_DIR, LAST_SEARCH),
            battle=session.battle_array,
            seed=session.seed,
            iterations=-1 if session.max_iterations is None else session.max_iterations,
            network=APP_MODEL if session.net is not None else "",  # "": rollouts
        )
        print(f"[MCTS] seed {session.seed}, start saved to {LAST_SEARCH}")
    except OSError:
        traceback.print_exc()


async def _launch(root_state: GameState, battle: np.ndarray, max_iterations: int | None) -> None:
    """Stop the current run (if any), then start a new independent one. A worth computation and a best-party
    pick stop too"""
    global _session  #pylint:disable=W0603
    await _stop_worth()
    await _stop_party()
    old = _session
    if old is not None:
        old.stop_event.set()
        if old.thread is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, old.thread.join, 5)

    session = Session(Node(root_state), battle.copy(), max_iterations)
    # In a thread: the first load folds the weights with njit code, which may still be compiling
    session.net = await asyncio.get_running_loop().run_in_executor(None, _search_net)
    session.thread = threading.Thread(
        target=_mcts_worker, args=(session, root_state), daemon=True
    )
    _session = session
    _record_search(session)
    # The old tree goes now: the websocket holds its session a moment longer, and the new search
    # would count that memory as taken
    if old is not None and (old.thread is None or not old.thread.is_alive()):
        _truncate_subtree(old.root, 0)
    session.thread.start()

# ─── REST endpoints ───────────────────────────────────────────────────────────

def _build_battle(config: BattleConfig) -> np.ndarray:
    """Battle array for a config: both parties, start of battle, trainer items, terrain (Utils/build.py)"""
    return build_battle(
        [p.model_dump() for p in config.my_team], [p.model_dump() for p in config.opp_team],
        config.trainer_items, config.terrain,
    )


_WARMUP_CONFIG = BattleConfig(
    my_team=[PokemonConfig(name="Charmander", level=5, ability="Blaze",
                           moves=["Scratch", "Growl", "Ember"], item="Oran Berry")],
    opp_team=[PokemonConfig(name="Squirtle", level=5, ability="Torrent", moves=["Tackle", "Tail Whip"]),
              PokemonConfig(name="Bulbasaur", level=5, ability="Overgrow", moves=["Tackle", "Growl"])],
    iterations=300,
    trainer_items=["Potion"],
)


def _warm_up() -> None:
    """Compile (or load from the Numba cache) everything a search runs, on a throwaway session,
    so the first real search doesn't wait on compilation"""
    global _warmup_running  #pylint:disable=W0603
    t0 = time.perf_counter()
    try:
        battle = _build_battle(_WARMUP_CONFIG)
        state = GameState(battle)
        net = _search_net()
        if net is not None:  # the searches' leaves
            session = Session(Node(state), battle.copy(), _WARMUP_CONFIG.iterations)
            session.net = net
            _mcts_worker(session, state)
            # The worth computation's searches: the network's values without the policy
            mcts_loop(Node(state), state, max_iterations=min(WORTH_ITERATIONS, _WARMUP_CONFIG.iterations),
                      terminal_iterations=10**9, net=net)
        # Rollouts: the searches when the network didn't load
        _mcts_worker(Session(Node(state), battle.copy(), _WARMUP_CONFIG.iterations), state)
        print(f"[warm-up] engine ready in {time.perf_counter() - t0:.1f}s")
    except Exception:
        traceback.print_exc()
    finally:
        _warmup_running = False


@app.post("/start")
async def start_mcts(config: BattleConfig) -> dict:
    """Start from app"""
    # Build everything BEFORE touching the current run, so a bad config
    # reports an error instead of killing a working search.
    lacks = trainer_lacks([p.model_dump() for p in config.opp_team], config.trainer_items)
    if lacks:
        return {"status": "error", "error": "Not supported yet: " + ", ".join(lacks)}
    try:
        battle = _build_battle(config)
    except Exception as exc:
        traceback.print_exc()
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    await _launch(GameState(battle), battle, config.iterations)
    return {"status": "started"}


class WorthRequest(BaseModel):
    """Compute the party's worth before a fight with trainer, for this run's starter and player"""
    my_team: list[PokemonConfig]
    trainer: str
    starter: str  # the run's starter, any stage of its line
    player: Literal["Male", "Female"]


def _worth_cache_path() -> str:
    """Sub-battle values of every worth computation, next to the box (WORTH_PLAN.md Step 4)"""
    return os.path.join(os.path.dirname(_BOX_PATH), "worth_cache.json")


_worth_cache: dict[str, float] | None = None  # loaded on the first computation


def _load_worth_cache() -> dict[str, float]:
    """The cache file, or an empty one when it's missing or unreadable (it only saves time)"""
    global _worth_cache  #pylint:disable=W0603
    if _worth_cache is None:
        try:
            with open(_worth_cache_path(), "r", encoding="utf-8") as f:
                _worth_cache = json.load(f)
        except (OSError, ValueError):
            _worth_cache = {}
    return _worth_cache


def _save_worth_cache() -> None:
    """Written whole through a temp file. A failed write only costs time"""
    if _worth_cache is None:
        return
    path = _worth_cache_path()
    try:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(_worth_cache, f)
        os.replace(path + ".tmp", path)
    except OSError:
        traceback.print_exc()


WORTH_NO_NETWORK = f"The network didn't load, so worth isn't computed: every member counts as {DEFAULT_WORTH}"


def _worth_worker(job: WorthJob, team: list[dict], req: WorthRequest) -> None:
    def progress(done, total):
        job.done, job.total = done, total
    try:
        net = _search_net()
        if net is None:
            job.error = WORTH_NO_NETWORK
            return
        out = compute_worth_values(team, req.trainer, base_form(req.starter), req.player,
                                   cache=_load_worth_cache(), progress=progress, stop=job.stop_event.is_set,
                                   net=net, iterations=WORTH_ITERATIONS)
        if out is not None:
            values, details = out
            scale = 100 / WORTH_D_REF
            job.result = {
                name: {
                    "worth": w, "now": round(d["now"]), "later": round(d["later"]),
                    "plans": d["plans"],
                    # The members it adds the most with (WORTH_PLAN.md: pair effects), on the worth scale
                    "partners": [[job.names[j], round(scale * e)]
                                 for j, e in sorted(d["pairs"].items(), key=lambda x: -x[1])[:2]
                                 if round(scale * e) > 0],
                }
                for name, w, d in zip(job.names, values, details)
            }
    except Exception:
        job.error = traceback.format_exc()
        traceback.print_exc()
    finally:
        _save_worth_cache()  # a stopped job's sub-battles too, so the next one resumes
        job.running = False


async def _stop_worth() -> None:
    """Stop a running worth computation and wait for its thread (one sub-battle, under a second)"""
    job = _worth_job
    if job is not None and job.running:
        job.stop_event.set()
        if job.thread is not None:
            await asyncio.get_running_loop().run_in_executor(None, job.thread.join, 10)


@app.post("/worth")
async def start_worth(req: WorthRequest) -> dict:
    """Start computing the party's worth (WORTH_PLAN.md Step 4). Refused while a search runs, so the search
    stays the only engine thread. A running computation is replaced: the party or trainer changed"""
    global _worth_job  #pylint:disable=W0603
    if _session is not None and _session.running:
        return {"status": "error", "error": "Stop the search first"}
    if _party_job is not None and _party_job.running:
        return {"status": "error", "error": "Wait for the best party first"}
    if req.trainer not in SCENARIO_TRAINERS:
        return {"status": "error", "error": f"Unknown trainer {req.trainer}"}
    if not req.my_team:
        return {"status": "error", "error": "The party is empty"}
    team = [p.model_dump() for p in req.my_team]
    try:
        fight_list(req.trainer, base_form(req.starter), req.player)
        build_battle(team, SCENARIO_TRAINERS[req.trainer]["team"])  # a bad party fails here, not in the thread
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    await _stop_worth()
    job = WorthJob((_worth_job.id + 1) if _worth_job else 1, [p.name for p in req.my_team])
    job.thread = threading.Thread(target=_worth_worker, args=(job, team, req), daemon=True)
    _worth_job = job
    job.thread.start()
    return {"status": "started", "id": job.id}


class PartyRequest(BaseModel):
    """Pick the best party from the box before a fight with trainer (docs/PARTY_PLAN.md Step 4)"""
    box: list[BoxEntry]  # as Setup has it, unsaved edits included; the death box is left out
    bag: dict[str, int] = Field(default_factory=dict)
    current: list[PokemonConfig] = Field(default_factory=list)  # the Setup party, checked against the pick
    trainer: str
    starter: str  # the run's starter, any stage of its line
    player: Literal["Male", "Female"]


PARTY_NO_NETWORK = "The network didn't load, so the best party can't be picked"


def _party_worker(job: PartyJob, req: PartyRequest) -> None:
    def progress(stage, done, total):
        job.stage, job.done, job.total = stage, done, total
    try:
        # The picker's time limit starts once the engine has compiled
        while _warmup_running and not job.stop_event.is_set():
            job.stage = "warm-up"
            time.sleep(0.2)
        if job.stop_event.is_set():
            return
        net = _search_net()
        if net is None:
            job.error = PARTY_NO_NETWORK
            return
        job.result = pick_best_party(
            [e.model_dump() for e in req.box], req.trainer, base_form(req.starter), req.player, req.bag, net,
            current=[p.model_dump() for p in req.current] or None, cache=_load_worth_cache(),
            progress=progress, stop=job.stop_event.is_set)
    except Exception:
        job.error = traceback.format_exc()
        traceback.print_exc()
    finally:
        _save_worth_cache()  # the box's prices are worth's sub-battles, so the next worth reuses them
        job.running = False


async def _stop_party() -> None:
    """Stop a running best-party pick and wait for its thread (one search, about a second)"""
    job = _party_job
    if job is not None and job.running:
        job.stop_event.set()
        if job.thread is not None:
            await asyncio.get_running_loop().run_in_executor(None, job.thread.join, 10)


@app.post("/best_party")
async def start_best_party(req: PartyRequest) -> dict:
    """Start picking the best party (docs/PARTY_PLAN.md Step 4). Refused while a search runs, so the search
    stays the only engine thread. A worth computation stops, and a running pick is replaced"""
    global _party_job  #pylint:disable=W0603
    if _session is not None and _session.running:
        return {"status": "error", "error": "Stop the search first"}
    entry = SCENARIO_TRAINERS.get(req.trainer)
    if entry is None:
        return {"status": "error", "error": f"Unknown trainer {req.trainer}"}
    lacks = trainer_lacks(entry["team"], entry.get("trainer_items", []))
    if lacks:
        return {"status": "error", "error": "Not supported yet: " + ", ".join(lacks)}
    cap = SPLIT_TOP[entry["split"]]
    try:
        fight_list(req.trainer, base_form(req.starter), req.player)
        members = members_of([e.model_dump() for e in req.box], cap)[0]
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if not members:
        return {"status": "error", "error": f"No living Pokémon at or under the level cap ({cap})"}
    await _stop_worth()
    await _stop_party()
    job = PartyJob((_party_job.id + 1) if _party_job else 1, req.trainer)
    job.thread = threading.Thread(target=_party_worker, args=(job, req), daemon=True)
    _party_job = job
    job.thread.start()
    return {"status": "started", "id": job.id}


@app.post("/best_party/stop")
async def stop_best_party() -> dict:
    """Stop the running best-party pick, if any"""
    await _stop_party()
    return {"status": "stopped"}


@app.get("/trainers")
async def get_trainers() -> dict:
    """Load trainer parties from TrainerDB.json, each with what it lacks ("lacks") when it lacks something."""
    try:
        trainer_db_path = os.path.join(_ROOT, "DataBase", "TrainerDB.json")
        with open(trainer_db_path, "r", encoding="utf-8") as f:
            trainers = json.load(f)
    except FileNotFoundError:
        return {}
    for entry in trainers.values():
        lacks = trainer_lacks(entry["team"], entry.get("trainer_items", []))
        if lacks:
            entry["lacks"] = lacks
    return trainers


@app.get("/encounters")
async def get_encounters() -> dict:
    """What can be met at each location, from EncounterDB.json."""
    with open(os.path.join(_ROOT, "DataBase", "EncounterDB.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/item-locations")
async def get_item_locations() -> dict:
    """Where each item, TM and plate is picked up, from ItemLocationDB.json."""
    with open(os.path.join(_ROOT, "DataBase", "ItemLocationDB.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
async def health() -> dict:
    """Answers whenever the event loop runs: the app asks once the WebSocket goes quiet"""
    return {"status": "ok"}


@app.post("/stop")
async def stop_mcts() -> dict:
    """
    STOP MCTS
    """
    if _session is not None:
        _session.stop_event.set()
    return {"status": "stopped"}

@app.get("/box")
async def get_box() -> list:
    """Load the player's Pokémon box from disk. No file or an empty one is an empty box (the committed
    file is empty). An unreadable one is an error, not an empty box: saving that would wipe the file."""
    try:
        with open(_BOX_PATH, "r", encoding="utf-8") as f:
            text = f.read()
        return json.loads(text) if text.strip() else []
    except FileNotFoundError:
        return []
    except ValueError as e:  # bad JSON and bad encoding are both ValueErrors
        raise HTTPException(500, f"Can't read {_BOX_PATH}: {e}") from e


@app.post("/box")
async def save_box(entries: list[BoxEntry]) -> dict:
    """Persist the player's Pokémon box to disk."""
    os.makedirs(os.path.dirname(_BOX_PATH), exist_ok=True)
    with open(_BOX_PATH, "w", encoding="utf-8") as f:
        json.dump([e.model_dump() for e in entries], f, indent=2)
    return {"status": "saved"}


def _bag_from_pickups(picked: list[str]) -> dict[str, int]:
    """The bag of a run saved before it had one: one of each item pickup already ticked"""
    with open(os.path.join(_ROOT, "DataBase", "ItemLocationDB.json"), "r", encoding="utf-8") as f:
        locations = json.load(f)["locations"]
    ticked = set(picked)
    bag: dict[str, int] = {}
    for pickups in locations.values():
        for pickup in pickups:
            if pickup["kind"] == "item" and pickup["id"] in ticked:
                bag[pickup["item"]] = bag.get(pickup["item"], 0) + 1
    return bag


@app.get("/nuzlocke")
async def get_nuzlocke() -> dict:
    """Load the Nuzlocke run. No file yet is an empty run. An unreadable file is an error, not an empty
    run: the tracker saves every change, so an empty answer would end up replacing the real run."""
    try:
        with open(_NUZLOCKE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        run = NuzlockeRun.model_validate(data)
        if isinstance(data, dict) and "bag" not in data:
            run.bag = _bag_from_pickups(run.items)
        return run.model_dump()
    except FileNotFoundError:
        return NuzlockeRun().model_dump()
    except ValueError as e:  # bad JSON and pydantic's ValidationError are both ValueErrors
        raise HTTPException(500, f"Can't read {_NUZLOCKE_PATH}: {e}") from e


@app.post("/nuzlocke")
async def save_nuzlocke(run: NuzlockeRun) -> dict:
    """Persist the Nuzlocke run, through a temp file so a crash mid-write can't lose it."""
    os.makedirs(os.path.dirname(_NUZLOCKE_PATH), exist_ok=True)
    temp_path = f"{_NUZLOCKE_PATH}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(run.model_dump(), f, indent=2)
    os.replace(temp_path, _NUZLOCKE_PATH)
    return {"status": "saved"}


@app.get("/node_info/{node_id}")
async def node_info(node_id: str) -> dict:
    """
    Node info
    """
    sess = _session
    if sess is None:
        return {"error": "no active battle"}
    root    = sess.root
    initial = cast(np.ndarray, sess.battle_array)

    node = _find_node(root, node_id)
    if node is None:
        return {"error": "node not found"}

    snap = node.snapshot

    def _entry(pok_id: int, hp: int, max_hp: int, slot: int, arr=None) -> dict:
        return {
            "slot":   slot,
            "pok_id": sprite_id(pok_id) if arr is None else battle_sprite(arr),
            "name":   PokIdToName.get(pok_id, "?").capitalize(),
            "hp":     hp,
            "max_hp": max_hp,
        }

    my_active_slot = snap.my_active
    my_active = (
        _entry(
            int(snap.my_slice[Pok.ID]),
            int(snap.my_slice[Pok.CURRENT_HP]),
            int(snap.my_slice[Pok.MAX_HP]),
            my_active_slot,
            snap.my_slice,
        )
        if my_active_slot >= 0 else None
    )

    opp_active = _entry(
        int(snap.opp_slice[Pok.ID]),
        int(snap.opp_slice[Pok.CURRENT_HP]),
        int(snap.opp_slice[Pok.MAX_HP]),
        snap.opp_active,
        snap.opp_slice,
    )

    my_bench = []
    for i in range(6):
        if i == my_active_slot:
            continue
        pok_id  = int(initial[i * POK_LEN + Pok.ID])
        bench_hp = int(snap.bench_delta[i, 0])
        if pok_id == 0 or bench_hp == 0:   # empty slot or fainted — skip
            continue
        my_bench.append(_entry(
            pok_id,
            bench_hp,
            bench_max_hp(snap, initial, i),
            i,
        ))

    return {"my_active": my_active, "opp_active": opp_active, "my_bench": my_bench}


@app.post("/spite_pp")
async def spite_pp(query: SpitePpQuery) -> dict:
    """The foe's moves whose PP Continue can't know because I used Spite on the way to the node"""
    sess = _session
    if sess is None:
        return {"error": "no active battle"}
    path = _clicked_path(sess.root, query.path, sess.battle_array)
    if not path or str(id(path[-1][2])) != query.node_id:
        return {"rows": []}
    return {"rows": spite_rows(sess.battle_array, path)}


@app.post("/continue_from_node")
async def continue_from_node(config: ContinueConfig) -> dict:
    """Continue from node"""
    sess = _session
    if sess is None:
        return {"error": "no active battle"}

    node = _find_node(sess.root, config.node_id)
    if node is None:
        return {"error": "node not found"}

    snap   = node.snapshot
    path   = _clicked_path(sess.root, config.path, sess.battle_array)
    opp_pp = {}
    if path and path[-1][2] is node:
        _seed_search()
        battle = real_position(sess.battle_array, path)
        # A click on an outcome sets no PP, so a Spite's moves get the guess the dialog shows
        for row in spite_rows(sess.battle_array, path):
            for move in row["moves"]:
                opp_pp[f"{row['slot']}:{move['move_slot']}"] = move["pp"]
    else:
        battle = reconstruct_battle_array(snap, sess.battle_array)

    if config.my_active_hp is not None and snap.my_active >= 0:
        battle[snap.my_active * POK_LEN + Pok.CURRENT_HP] = config.my_active_hp
    if config.opp_active_hp is not None:
        battle[(snap.opp_active + 6) * POK_LEN + Pok.CURRENT_HP] = config.opp_active_hp
    for slot, hp in config.bench_hps.items():
        battle[int(slot) * POK_LEN + Pok.CURRENT_HP] = hp
    # What I set for the moves a Spite of mine may have cut, the arithmetic can't know it
    for key, pp in (config.opp_pp or opp_pp).items():
        foe, move_slot = (int(x) for x in key.split(":"))
        battle[(foe + 6) * POK_LEN + Pok.MOVE1_ID + move_slot * MOVE_STRIDE + Move.PP] = pp

    await _launch(GameState(battle), battle, config.iterations)
    return {"status": "started"}

# ─── WebSocket ────────────────────────────────────────────────────────────────

def _worth_status() -> dict | None:
    return None if _worth_job is None else _worth_job.status()


def _party_status() -> dict | None:
    return None if _party_job is None else _party_job.status()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    """
    Websocket
    """
    await ws.accept()
    loop = asyncio.get_running_loop()
    last_sess: Session | None = None
    last_sent = -1

    try:
        while True:
            sess = _session
            if sess is None:
                await ws.send_json({"type": "status", "iterations": 0, "running": False,
                                    "compiling": _warmup_running, "worth": _worth_status(),
                                    "best_party": _party_status()})
            else:
                iterations = sess.iterations
                changed = sess is not last_sess or iterations != last_sent
                if changed and sess.root.visits > 0:
                    tree = await loop.run_in_executor(
                        None, serialize_node, sess.root, sess.battle_array
                    )
                    await ws.send_json({
                        "type": "tree_update",
                        "iterations": iterations,
                        "running": sess.running,
                        "stopped_by": sess.stopped_by,
                        "settled": sess.settled,
                        "error": sess.error,
                        "compiling": _warmup_running,
                        "worth": _worth_status(),
                        "best_party": _party_status(),
                        "tree": tree,
                    })
                    last_sess, last_sent = sess, iterations
                else:
                    await ws.send_json({
                        "type": "status",
                        "iterations": iterations,
                        "running": sess.running,
                        "stopped_by": sess.stopped_by,
                        "settled": sess.settled,
                        "error": sess.error,
                        "compiling": _warmup_running,
                        "worth": _worth_status(),
                        "best_party": _party_status(),
                    })
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass
