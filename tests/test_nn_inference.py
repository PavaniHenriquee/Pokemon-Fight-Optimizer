"""NeuralNetwork/inference.py and weights.py: the packed njit forward matches the unfolded numpy
reference, probabilities are masked and sum to 1, bench order doesn't matter, the leaf value prices
every death set like evaluate_terminal, and the weights file round-trips and refuses what doesn't fit"""
import itertools
import random
import warnings
import numpy as np
import pytest
from Models.constants import _FIELD_MY_POK, _FIELD_OPP_POK, _POK_CURRENT_HP, _FIELD_TURN, _POK_ID, _POK_WORTH
from Models.idx_const import POK_LEN
from NeuralNetwork import inference as I
from NeuralNetwork import weights as W
from NeuralNetwork.scenarios import scenario, scenario_battle, SPLITS
from SearchEngine.mcts_eval import DEATH_COST, DEATH_STEP, MIN_WIN_VALUE, evaluate_terminal
from battle_driver import SCENARIOS, build_scenario, play_battle

TOL = 1e-5


def _states():
    """Start states of the engine scenarios and one sampled battle per split, plus states from
    played battles, some with my Pokemon fainted"""
    states = []

    def grab(arr, _action):
        states.append(arr.copy())

    for name in SCENARIOS:
        states.append(build_scenario(name))
    for split in SPLITS:
        states.append(scenario_battle(scenario(1, split)))
    for seed, name in enumerate(list(SCENARIOS)[:4]):
        play_battle(build_scenario(name), seed, on_turn=grab)
    play_battle(scenario_battle(scenario(2, SPLITS[-1])), 2, on_turn=grab)
    return states[:len(SCENARIOS) + len(SPLITS)] + states[len(SCENARIOS) + len(SPLITS)::4]


@pytest.fixture(name="states", scope="module")
def fixture_states():
    """States shared by the module, played once"""
    return _states()


@pytest.fixture(name="model", scope="module")
def fixture_model():
    """Random weights at the default widths"""
    return W.random_model(seed=11)


@pytest.fixture(name="net", scope="module")
def fixture_net(model):
    """The packed form of the model"""
    return I.pack(model)


def _run(arr, net):
    w, dims = net
    feats, ids, slot_map, scratch, probs = I.new_buffers(dims)
    I.evaluate(arr, w, dims, feats, ids, slot_map, scratch, probs)
    return probs.astype(np.float64), feats, ids, slot_map, I.value_scratch(scratch)[0].astype(np.float64)


def _my_dead(arr):
    team = [arr[i * POK_LEN] != 0 for i in range(6)]
    alive = [arr[i * POK_LEN] != 0 and arr[i * POK_LEN + _POK_CURRENT_HP] > 0 for i in range(6)]
    return sum(team), sum(team) - sum(alive)


def test_matches_reference(states, model, net):
    """Folded tables, sliced kernels and pooling give the unfolded network's output"""
    bad = []
    for k, arr in enumerate(states):
        probs, feats, ids, slot_map, who = _run(arr, net)
        ref, ref_who = I.reference(model, feats, ids, slot_map)
        if np.abs(probs - ref).max() > TOL or np.abs(who - ref_who).max() > TOL:
            bad.append((k, probs.round(4).tolist(), ref.round(4).tolist(), who.round(4).tolist(),
                        ref_who.round(4).tolist()))
    assert not bad, bad


def test_matches_reference_at_wider_widths(states):
    """NN_PLAN 8g's 48/96/192: the slices and scratch follow the file's widths, the who head's input too"""
    model = W.random_model(dict(W.DEFAULT_WIDTHS, move=48, pokemon=96, hidden=192), seed=12)
    net = I.pack(model)
    for arr in states:
        probs, feats, ids, slot_map, who = _run(arr, net)
        ref, ref_who = I.reference(model, feats, ids, slot_map)
        assert np.abs(probs - ref).max() < TOL and np.abs(who - ref_who).max() < TOL


def test_probabilities_are_masked_and_sum_to_one(states, net):
    """Wins with fewer deaths than already happened, or with the whole party dead, get 0"""
    saw_dead = False
    for arr in states:
        probs, *_ = _run(arr, net)
        assert abs(probs.sum() - 1.0) < TOL
        assert (probs >= 0.0).all()
        team, dead = _my_dead(arr)
        saw_dead |= dead > 0
        for d in range(6):
            if d < dead or d > team - 1:
                assert probs[1 + d] == 0.0, (d, dead, team, probs)
            else:
                assert probs[1 + d] > 0.0
        assert probs[0] > 0.0
    assert saw_dead, "no state with a fainted Pokemon of mine, the mask isn't tested"


def _shuffle_bench(arr, rng):
    """The same state with each side's bench in another party order"""
    out = arr.copy()
    for side, active_idx in ((0, _FIELD_MY_POK), (1, _FIELD_OPP_POK)):
        active = arr[active_idx]
        bench = [i for i in range(6) if i != active]
        order = bench[:]
        rng.shuffle(order)
        for src, dst in zip(bench, order):
            a = (side * 6 + src) * POK_LEN
            b = (side * 6 + dst) * POK_LEN
            out[b:b + POK_LEN] = arr[a:a + POK_LEN]
    return out


def test_bench_order_does_not_matter(states, net):
    """The classes, the leaf value and each Pokemon's who logit don't depend on the bench's party order"""
    rng = random.Random(3)
    holder = I.Net(*net)
    for arr in states:
        probs, *_ = _run(arr, net)
        value = holder.leaf_value(arr)
        who = sorted(_run(arr, net)[4].round(4).tolist())
        for _ in range(2):
            shuffled = _shuffle_bench(arr, rng)
            assert np.abs(probs - _run(shuffled, net)[0]).max() < TOL
            assert np.allclose(value, holder.leaf_value(shuffled), atol=TOL)
            assert sorted(_run(shuffled, net)[4].round(4).tolist()) == who


def _with_worths(arr, rng):
    """The same state with worths drawn from 0-400 for my Pokemon"""
    out = arr.copy()
    for i in range(6):
        if out[i * POK_LEN + _POK_ID]:
            out[i * POK_LEN + _POK_WORTH] = rng.integers(0, 401)
    return out


def _brute_value(probs, who, exists, alive, worth, turn_penalty):
    """outcome_value by itertools: every set of the live ones but all of them, weighted within its size"""
    live = [s for s in range(6) if (alive >> s) & 1]
    gone = [s for s in range(6) if (exists >> s) & 1 and not (alive >> s) & 1]
    value = 0.0
    for k in range(len(live)):
        d = len(gone) + k
        if d > 5:
            continue
        sets = list(itertools.combinations(live, k))
        weights = [np.exp(sum(who[s] for s in S)) for S in sets]
        for S, weight in zip(sets, weights):
            cost = DEATH_COST * sum(worth[s] for s in gone + list(S)) / 100
            win_value = 1.0 if d == 0 else 1.0 - DEATH_STEP - cost
            value += probs[1 + d] * weight / sum(weights) * max(MIN_WIN_VALUE, win_value - turn_penalty)
    return value


def test_leaf_value_follows_the_classes_and_the_who_head(states, net):
    """win is P(win), dead the expected deaths over the wins, value every death set's evaluate_terminal value
    less the turn penalty, weighted by its class and the who head, the same through Net. With every worth at
    100 it's the class formula, whatever the who head says"""
    w, dims = net
    holder = I.Net(w, dims)
    rng = np.random.default_rng(4)
    for base in states:
        for arr in (base, _with_worths(base, rng)):
            probs, feats, _, slot_map, who = _run(arr, net)
            value, win, dead = holder.leaf_value(arr)
            penalty = min(0.10, arr[_FIELD_TURN] * 0.0005)
            assert np.isclose(win, 1.0 - probs[0], atol=TOL)
            assert np.isclose(dead, sum(probs[1 + d] * d for d in range(6)), atol=TOL)
            worth = np.zeros(6, dtype=np.float32)
            exists, alive = I.my_slots(arr, feats, slot_map, worth)
            assert np.isclose(value, _brute_value(probs, who, exists, alive, worth, penalty), atol=TOL)
            if (worth[[s for s in range(6) if (exists >> s) & 1]] == 100).all():
                classes = [1.0] + [1.0 - DEATH_STEP - DEATH_COST * d for d in range(1, 6)]
                expected = sum(probs[1 + d] * max(MIN_WIN_VALUE, classes[d] - penalty) for d in range(6))
                assert np.isclose(value, expected, atol=TOL)
            team, dead_now = _my_dead(arr)
            if win > TOL:
                assert dead_now - TOL <= dead / win <= team - 1 + TOL


def test_outcome_value_matches_brute_force_and_its_marginals_sum_to_dead():
    """Random classes (masked like mask_classes), who logits, worths and parties"""
    rng = np.random.default_rng(9)
    marg = np.zeros(6)
    e = np.zeros(7)
    for _ in range(300):
        exists = int(rng.integers(1, 64))
        alive = exists & int(rng.integers(0, 64))
        if not alive:
            alive = exists & -exists
        team, n_alive = bin(exists).count("1"), bin(alive).count("1")
        probs = rng.dirichlet(np.ones(7))
        for d in range(6):
            if d < team - n_alive or d > team - 1:
                probs[1 + d] = 0.0
        probs /= probs.sum()
        who = rng.normal(0.0, 2.0, 6)
        worth = rng.integers(0, 401, 6).astype(np.float64)
        penalty = float(rng.uniform(0.0, 0.1))
        value, win, dead = I.outcome_value(probs, who, exists, alive, worth, penalty, marg, e)
        assert np.isclose(value, _brute_value(probs, who, exists, alive, worth, penalty), atol=1e-9)
        assert np.isclose(win, 1.0 - probs[0]) and np.isclose(marg.sum(), dead)
        assert (marg[[s for s in range(6) if not (exists >> s) & 1]] == 0).all()


def test_outcome_value_takes_who_logits_far_apart():
    """loop_gen3's crash (2026-11-22, seed 1130100597): six alive with who logits 2.5 to 38.6, so every set of
    five weighs about e^-105, below float32. The leaf's classes, who logits, worths and marginals are float32"""
    probs = np.array([0.0, 0.4306, 0.0624, 0.5055, 0.0015, 0.0, 1e-7], dtype=np.float32)
    probs /= probs.sum()
    who = np.array([38.5594, 13.382467, 5.5874166, 2.457941, 13.572811, 16.506338], dtype=np.float32)
    worth = np.array([37, 39, 147, 355, 18, 1], dtype=np.float32)
    marg = np.zeros(6, dtype=np.float32)
    value, _, dead = I.outcome_value(probs, who, 63, 63, worth, 0.01, marg, np.zeros(7))
    assert np.isfinite(value)
    assert np.isclose(value, _brute_value(probs, who.astype(np.float64), 63, 63, worth, 0.01), atol=1e-6)
    assert np.isclose(marg.sum(), dead, atol=1e-6)


def test_a_certain_outcome_is_evaluate_terminal():
    """One class with all the weight and a who head sure of the set give evaluate_terminal's value for the
    battle that ends with that set dead"""
    rng = np.random.default_rng(2)
    marg = np.zeros(6)
    e = np.zeros(7)
    for seed, split in enumerate(SPLITS):
        arr = _with_worths(scenario_battle(scenario(seed + 5, split)), rng)
        arr[_FIELD_TURN] = 40
        mine = [i for i in range(6) if arr[i * POK_LEN + _POK_ID]]
        exists = sum(1 << i for i in mine)
        worth = np.array([arr[i * POK_LEN + _POK_WORTH] for i in range(6)], dtype=np.float64)
        for k in range(len(mine)):
            dead_set = mine[1:k + 1]
            end = arr.copy()
            for i in dead_set + list(range(6, 12)):
                end[i * POK_LEN + _POK_CURRENT_HP] = 0
            want, won, _ = evaluate_terminal(end)
            assert won == 1
            probs = np.zeros(7)
            probs[1 + k] = 1.0
            who = np.array([30.0 if i in dead_set else -30.0 for i in range(6)])
            value = I.outcome_value(probs, who, exists, exists, worth, min(0.10, 40 * 0.0005), marg, e)[0]
            assert np.isclose(value, want, atol=1e-9), (split, dead_set, value, want)


def test_evaluate_reads_only(states, net):
    for arr in states[:5]:
        before = arr.copy()
        _run(arr, net)
        assert (arr == before).all()


def test_save_load_round_trip(tmp_path, model, net):
    path = tmp_path / "net.npz"
    W.save(path, model)
    w, dims = I.load_net(path)
    assert (dims == net[1]).all()
    assert np.array_equal(w, net[0])
    assert W.load(path).meta == model.meta


def _saved_with(tmp_path, model, **meta):
    changed = W.Model(dict(model.params), dict(model.vocab), dict(model.meta) | meta)
    path = tmp_path / "net.npz"
    W.save(path, changed)
    return path


@pytest.mark.parametrize("key", ["layout_hash", "encoder_hash", "format"])
def test_mismatch_is_refused(tmp_path, model, key):
    path = _saved_with(tmp_path, model, **{key: "something else"})
    with pytest.raises(W.WeightsMismatch):
        W.load(path)


def test_wrong_shape_is_refused(tmp_path, model):
    params = dict(model.params)
    params["head2.W"] = params["head2.W"][:, :-1]
    path = tmp_path / "net.npz"
    W.save(path, W.Model(params, model.vocab, model.meta))
    with pytest.raises(W.WeightsMismatch):
        W.load(path)


def test_engine_change_only_warns(tmp_path, model):
    path = _saved_with(tmp_path, model, engine_hash="old engine")
    with pytest.warns(UserWarning, match="engine changed"):
        W.load(path)


def test_unknown_names_use_the_unknown_row(tmp_path, model):
    """A move the file doesn't know maps to row 0, the rest keep their rows by name"""
    vocab = dict(model.vocab)
    moves = list(vocab["move"])
    dropped = moves.pop(5)
    vocab["move"] = tuple(moves)
    params = dict(model.params)
    params["emb.move"] = np.delete(params["emb.move"], 5, axis=0)
    path = tmp_path / "net.npz"
    W.save(path, W.Model(params, vocab, model.meta))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = W.load(path)
    assert any(dropped in str(c.message) for c in caught)
    rows, missing = W.engine_rows(loaded.vocab["move"], "move")
    assert missing == [dropped]
    assert rows[4] == 0
    assert rows[5] == 5
