"""Runs the real Numba-compiled engine + search in a subprocess (the rest of the suite has
JIT disabled). This is what catches typing errors, untyped None, unsupported Python in
@njit code, and errors that only exist compiled (e.g. ZeroDivisionError instead of inf).

    pytest -m jit

First run compiles everything (~1 min). The compile cache lives in
.numba_cache/tests/<hash of all project .py files>, so an unchanged codebase reruns in
seconds and ANY source edit forces a clean compile (Numba's own cache doesn't notice edits
to functions called from another file).
"""
import json
import os
import subprocess
import sys
import numpy as np
import pytest
from battle_driver import SCENARIOS, build_scenario
from NeuralNetwork import models as nn_models
from NeuralNetwork import inference as nn_inference, weights as nn_weights
from NeuralNetwork.scenarios import scenario, scenario_battle, SPLITS
from Utils.jit_cache import cache_dir
from Models.constants import _FIELD_TURN
from SearchEngine.mcts_eval import DEATH_STEP, DEATH_COST, MIN_WIN_VALUE
from SearchEngine.models import valid_action_mask

pytestmark = pytest.mark.jit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils", "tests")

SCRIPT = r"""
import json, random, sys
import numpy as np
import numba
sys.path.insert(0, "tests")
import battle_driver as bd
from SearchEngine.models import GameState, Node, real_position
from SearchEngine import my_mcts
from SearchEngine.my_mcts import mcts_loop
from SearchEngine.mcts_eval import rollout_arr


# Numba has its own RNG, random.seed in Python doesn't reach compiled code.
# Plain numba.njit on purpose: a function defined in a -c script can't be cached.
@numba.njit
def seed_numba(seed):
    random.seed(seed)
    np.random.seed(seed)


results = {}
for name in bd.SCENARIOS:
    try:
        for seed in range(30):
            seed_numba(seed)
            arr = bd.build_scenario(name)
            bd.play_battle(arr, seed)
            assert bd.is_over(arr), f"seed {seed} didn't finish"
        seed_numba(1234)
        for _ in range(30):
            value, win, dead = rollout_arr(bd.build_scenario(name))
            assert 0.0 <= value <= 1.0
        results[name] = "ok"
    except Exception as exc:
        results[name] = f"{type(exc).__name__}: {exc}"

try:
    seed_numba(37)
    state = GameState(bd.build_scenario("starters"))
    root = Node(state)
    mcts_loop(root, state, max_iterations=600, terminal_iterations=10**9)
    assert root.visits == 600, root.visits
    action, kids = next(iter(root.children.items()))
    node = kids[0]
    did = node.snapshot.opp_move_idx
    # The move its snapshot has, then one it doesn't: that one runs the last step again
    for really_did in (did, did + 4):
        out = real_position(state.battle_array, [(root, action, node, really_did)])
        assert out.shape == state.battle_array.shape
    results["mcts"] = "ok"
except Exception as exc:
    results["mcts"] = f"{type(exc).__name__}: {exc}"

try:
    from NeuralNetwork import models as nn_models
    from NeuralNetwork.scenarios import scenario, scenario_battle, SPLITS
    encoded = {}
    for key, arr in [(n, bd.build_scenario(n)) for n in bd.SCENARIOS] + [
        (s, scenario_battle(scenario(1, s))) for s in SPLITS
    ]:
        before = arr.copy()
        encoded[key] = nn_models.to_nn_input(arr).tolist()
        assert (arr == before).all(), f"{key}: encode wrote to the array"
    seed_numba(5)
    arr = bd.build_scenario("starters")
    bd.play_battle(arr, 5)
    nn_models.to_nn_input(arr)
    results["encoder"] = "ok"
    results["encoded"] = encoded
except Exception as exc:
    results["encoder"] = f"{type(exc).__name__}: {exc}"

try:
    from NeuralNetwork import inference as nn_inference, weights as nn_weights
    w, dims = nn_inference.pack(nn_weights.random_model(seed=11))
    probs = {}
    who = {}
    for key, arr in [(n, bd.build_scenario(n)) for n in bd.SCENARIOS] + [
        (s, scenario_battle(scenario(1, s))) for s in SPLITS
    ]:
        probs[key] = nn_inference.evaluate_array(arr, w, dims).tolist()
        who[key] = nn_inference.who_array(arr, w, dims).tolist()
    results["inference"] = "ok"
    results["probs"] = probs
    results["who"] = who
    results["leaf_worths"] = {s: list(nn_inference.Net(w, dims).leaf_value(scenario_battle(scenario(1, s))))
                              for s in SPLITS}
except Exception as exc:
    results["inference"] = f"{type(exc).__name__}: {exc}"

try:
    net = nn_inference.Net(w, dims)
    results["leaf"] = {n: list(net.leaf_value(bd.build_scenario(n))) for n in bd.SCENARIOS}
    root_state = GameState(bd.build_scenario("starters"))
    root = Node(root_state)
    mcts_loop(root, root_state, max_iterations=300, terminal_iterations=10**9, net=net)
    assert root.visits == 300
    results["network_search"] = "ok"
except Exception as exc:
    results["network_search"] = f"{type(exc).__name__}: {exc}"

try:
    from SearchEngine.models import valid_action_mask
    model = nn_weights.random_model(dict(nn_weights.DEFAULT_WIDTHS, policy=32), seed=11)
    policy_net = nn_inference.Net(*nn_inference.pack(model), policy=nn_inference.pack_policy(model))
    results["priors"] = {}
    results["policy_leaf"] = {}
    for key, arr in [(n, bd.build_scenario(n)) for n in bd.SCENARIOS] + [
        (s, scenario_battle(scenario(1, s))) for s in SPLITS
    ]:
        priors = np.zeros(nn_inference.N_ACTIONS)
        mask = int(valid_action_mask(arr))
        results["policy_leaf"][key] = list(policy_net.leaf_policy(arr, mask, priors))
        results["priors"][key] = priors.tolist()
    results["policy"] = "ok"
except Exception as exc:
    results["policy"] = f"{type(exc).__name__}: {exc}"

try:
    my_mcts.PUCT_C = 0.3
    root = Node(root_state)
    mcts_loop(root, root_state, max_iterations=600, terminal_iterations=10**9, net=net)
    assert root.visits == 600
    results["puct_search"] = "ok"
except Exception as exc:
    results["puct_search"] = f"{type(exc).__name__}: {exc}"
finally:
    my_mcts.PUCT_C = 0.0

try:
    my_mcts.PUCT_C, my_mcts.PRIOR_EVEN = 1.0, 0.25
    root = Node(root_state)
    mcts_loop(root, root_state, max_iterations=600, terminal_iterations=10**9, net=policy_net)
    assert root.visits == 600 and root.priors is None
    assert any(k.priors is not None for kids in root.children.values() for k in kids)
    results["policy_search"] = "ok"
except Exception as exc:
    results["policy_search"] = f"{type(exc).__name__}: {exc}"
finally:
    my_mcts.PUCT_C, my_mcts.PRIOR_EVEN = 0.0, 1.0

try:
    from SearchEngine.worth import worth

    def mon(name, gender, level, ability, nature, moves):
        return {"name": name, "gender": gender, "level": level, "ability": ability, "nature": nature,
                "moves": moves, "ivs": {k: 31 for k in ("HP", "Attack", "Defense", "Special Attack",
                                                        "Special Defense", "Speed")}}
    party = [mon("Staraptor", "Female", 18, "Intimidate", "Adamant",
                 ["Wing Attack", "Quick Attack", "Double Team", "Aerial Ace"]),
             mon("Roserade", "Female", 16, "Natural Cure", "Timid",
                 ["Magical Leaf", "Stun Spore", "Leech Seed", "Poison Sting"]),
             mon("Gyarados", "Male", 19, "Intimidate", "Careful", ["Bite", "Water Gun", "Leer", "Protect"]),
             mon("Onix", "Male", 15, "Rock Head", "Impish", ["Rock Throw", "Bind", "Screech", "Harden"])]
    # Gardenia's Grass team from Roark's split: a later split, so the party is projected to it
    from SearchEngine.sets import Budget
    # A small set search (Step 4b), real judge battles and support step, no table
    w, details = worth(party, "Gym Leader Roark 1", "Chimchar", "Male", fights=[("Gym Leader Gardenia 1", 1)],
                       set_budget=Budget(iterations=50, repeats=1, screen=1, keep=2, rounds=1, damaging=4,
                                         support_samples=2), set_rows={})
    results["worth_values"] = {"w": w, "now": [d["now"] for d in details], "later": [d["later"] for d in details]}
    results["worth"] = "ok"
except Exception as exc:
    results["worth"] = f"{type(exc).__name__}: {exc}"

print("JIT_RESULTS=" + json.dumps(results))
"""

CASES = list(SCENARIOS) + [
    "mcts", "encoder", "inference", "network_search", "policy", "puct_search", "policy_search", "worth",
]


@pytest.fixture(scope="module", name="jit_results")
def fixture_jit_results():
    """Run the compiled smoke script once for the whole module"""
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_DISABLE_JIT"}
    env["NUMBA_CACHE_ON"] = "1"
    env["NUMBA_CACHE_DIR"] = cache_dir("tests", SOURCE_DIRS, ROOT)
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", SCRIPT],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=900, check=False,
    )
    line = next((l for l in proc.stdout.splitlines() if l.startswith("JIT_RESULTS=")), None)
    assert line, f"JIT subprocess crashed (exit {proc.returncode}):\n{proc.stderr[-4000:]}"
    return json.loads(line[len("JIT_RESULTS="):])


@pytest.mark.parametrize("case", CASES)
def test_compiled(jit_results, case):
    """Seeded battles + rollouts per scenario, and a short MCTS, all compiled"""
    assert jit_results[case] == "ok", jit_results[case]


def test_compiled_encoder_matches_python(jit_results):
    """The compiled encoder gives the same features as the pure Python one on start states"""
    assert jit_results["encoder"] == "ok", jit_results["encoder"]
    arrays = {n: build_scenario(n) for n in SCENARIOS} | {s: scenario_battle(scenario(1, s)) for s in SPLITS}
    bad = []
    for key, arr in arrays.items():
        compiled = np.array(jit_results["encoded"][key], dtype=np.float32)
        if not np.allclose(compiled, nn_models.to_nn_input(arr), atol=1e-6):
            bad.append(key)
    assert not bad, f"compiled and Python encodes differ: {bad}"


def test_compiled_inference_matches_reference(jit_results):
    """The compiled fastmath forward gives the numpy reference's probabilities and who logits on start
    states"""
    assert jit_results["inference"] == "ok", jit_results["inference"]
    model = nn_weights.random_model(seed=11)
    arrays = {n: build_scenario(n) for n in SCENARIOS} | {s: scenario_battle(scenario(1, s)) for s in SPLITS}
    bad = []
    for key, arr in arrays.items():
        feats, ids, slot_map = nn_models.new_buffers()
        nn_models.encode(arr, feats, ids, slot_map)
        ref, ref_who = nn_inference.reference(model, feats, ids, slot_map)
        if (np.abs(np.array(jit_results["probs"][key]) - ref).max() > 1e-4
                or np.abs(np.array(jit_results["who"][key]) - ref_who).max() > 1e-4):
            bad.append(key)
    assert not bad, f"compiled forward and the reference differ: {bad}"


def test_compiled_leaf_value_prices_each_death_by_worth(jit_results):
    """On the sampled scenarios, with their mixed worths, the compiled leaf value is outcome_value run in
    Python on the reference's outputs"""
    assert jit_results["inference"] == "ok", jit_results["inference"]
    model = nn_weights.random_model(seed=11)
    for split in SPLITS:
        arr = scenario_battle(scenario(1, split))
        feats, ids, slot_map = nn_models.new_buffers()
        nn_models.encode(arr, feats, ids, slot_map)
        probs, who = nn_inference.reference(model, feats, ids, slot_map)
        worth = np.zeros(6)
        exists, alive = nn_inference.my_slots(arr, feats, slot_map, worth)
        turn_penalty = min(0.10, arr[_FIELD_TURN] * 0.0005)
        want = nn_inference.outcome_value(probs, who, exists, alive, worth, turn_penalty, np.zeros(6),
                                          np.zeros(7))
        assert np.allclose(jit_results["leaf_worths"][split], want, atol=1e-4), split


def test_compiled_leaf_value_follows_the_probabilities(jit_results):
    """The compiled leaf value is each win class's value less the turn penalty, floored like evaluate_terminal's,
    weighted by the compiled probabilities (these scenarios have every worth at 100)"""
    assert jit_results["network_search"] == "ok", jit_results["network_search"]
    for key in SCENARIOS:
        probs = np.array(jit_results["probs"][key])
        value, win, dead = jit_results["leaf"][key]
        turn_penalty = min(0.10, build_scenario(key)[_FIELD_TURN] * 0.0005)
        classes = [1.0] + [1.0 - DEATH_STEP - DEATH_COST * d for d in range(1, 6)]
        expected = sum(probs[1 + d] * max(MIN_WIN_VALUE, classes[d] - turn_penalty) for d in range(6))
        assert np.isclose(win, 1 - probs[0], atol=1e-5)
        assert np.isclose(dead, sum(probs[1 + d] * d for d in range(6)), atol=1e-5)
        assert np.isclose(value, expected, atol=1e-5)


def test_compiled_policy_matches_python(jit_results):
    """leaf_policy compiled gives the same leaf and priors as the same code run in Python (JIT is off here)"""
    assert jit_results["policy"] == "ok", jit_results["policy"]
    model = nn_weights.random_model(dict(nn_weights.DEFAULT_WIDTHS, policy=32), seed=11)
    net = nn_inference.Net(*nn_inference.pack(model), policy=nn_inference.pack_policy(model))
    arrays = {n: build_scenario(n) for n in SCENARIOS} | {s: scenario_battle(scenario(1, s)) for s in SPLITS}
    for key, arr in arrays.items():
        priors = np.zeros(nn_inference.N_ACTIONS)
        leaf = net.leaf_policy(arr, int(valid_action_mask(arr)), priors)
        assert np.allclose(jit_results["priors"][key], priors, atol=1e-4), key
        assert np.allclose(jit_results["policy_leaf"][key], leaf, atol=1e-4), key


def test_compiled_worth_orders_the_party(jit_results):
    """WORTH_PLAN.md Step 4: against Gardenia's Grass team (a later split) Staraptor, a Flying type, is worth
    far more than Onix, which fights as a Steelix with Rock and Normal moves, and all of it counts as later"""
    assert jit_results["worth"] == "ok", jit_results["worth"]
    values = jit_results["worth_values"]
    staraptor, _, _, onix = values["w"]
    assert staraptor > onix + 100
    assert values["now"] == [0, 0, 0, 0] and values["later"][0] > 0
