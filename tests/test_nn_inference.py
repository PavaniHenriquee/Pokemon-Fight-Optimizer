"""NeuralNetwork/inference.py and weights.py: the packed njit forward matches the unfolded numpy
reference, probabilities are masked and sum to 1, bench order doesn't matter, and the weights
file round-trips and refuses what doesn't fit"""
import random
import warnings
import numpy as np
import pytest
from Models.constants import _FIELD_MY_POK, _FIELD_OPP_POK, _POK_CURRENT_HP, _FIELD_TURN
from Models.idx_const import POK_LEN
from NeuralNetwork import inference as I
from NeuralNetwork import weights as W
from NeuralNetwork.scenarios import scenario, scenario_battle, SPLITS
from NeuralNetwork.trainset import CLASS_VALUES
from SearchEngine.mcts_eval import MIN_WIN_VALUE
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
    return probs.astype(np.float64), feats, ids, slot_map


def _my_dead(arr):
    team = [arr[i * POK_LEN] != 0 for i in range(6)]
    alive = [arr[i * POK_LEN] != 0 and arr[i * POK_LEN + _POK_CURRENT_HP] > 0 for i in range(6)]
    return sum(team), sum(team) - sum(alive)


def test_matches_reference(states, model, net):
    """Folded tables, sliced kernels and pooling give the unfolded network's output"""
    bad = []
    for k, arr in enumerate(states):
        probs, feats, ids, slot_map = _run(arr, net)
        ref = I.reference(model, feats, ids, slot_map)
        if np.abs(probs - ref).max() > TOL:
            bad.append((k, probs.round(4).tolist(), ref.round(4).tolist()))
    assert not bad, bad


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
    rng = random.Random(3)
    for arr in states:
        probs, *_ = _run(arr, net)
        for _ in range(2):
            shuffled, *_ = _run(_shuffle_bench(arr, rng), net)
            assert np.abs(probs - shuffled).max() < TOL


def test_leaf_value_follows_the_classes(states, net):
    """win is P(win), dead the expected deaths over the wins, value the win class values less the turn
    penalty, floored like evaluate_terminal's, the same through Net"""
    w, dims = net
    holder = I.Net(w, dims)
    for arr in states:
        probs = _run(arr, net)[0]
        value, win, dead = holder.leaf_value(arr)
        penalty = min(0.10, arr[_FIELD_TURN] * 0.0005)
        assert np.isclose(win, 1.0 - probs[0], atol=TOL)
        assert np.isclose(dead, sum(probs[1 + d] * d for d in range(6)), atol=TOL)
        wins = np.maximum(MIN_WIN_VALUE, CLASS_VALUES[1:] - penalty)
        assert np.isclose(value, probs[1:] @ wins, atol=TOL)
        team, dead_now = _my_dead(arr)
        if win > TOL:
            assert dead_now - TOL <= dead / win <= team - 1 + TOL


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
