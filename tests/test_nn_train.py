"""NeuralNetwork/train.py, trainset.py and gate.py: the torch network is inference.reference, its export
loads, the split is by scenario, targets respect the class mask, a training pass runs on a shard and Gate 1
scores what it should. Skipped without torch (requirements-train.txt)."""
import importlib
import numpy as np
import pytest
from NeuralNetwork import gate, inference, trainset, weights
from NeuralNetwork.datagen import SHARD_FORMAT, write_shard
from NeuralNetwork.models import layout_hash
from NeuralNetwork.scenarios import SPLITS, scenario, scenario_battle
from NeuralNetwork.weights import CLASSES
from Utils.jit_cache import source_hash
from battle_driver import SCENARIOS, build_scenario, play_battle

torch = pytest.importorskip("torch")
T = importlib.import_module("NeuralNetwork.train")

TOL = 1e-5


def _states():
    """Start states of one scenario per split plus states of played battles, some with Pokemon fainted"""
    states = [scenario_battle(scenario(1, split)) for split in SPLITS]
    played = []
    for seed, name in enumerate(list(SCENARIOS)[:2]):
        play_battle(build_scenario(name), seed, on_turn=lambda arr, _a: played.append(arr.copy()))
    return states + played[::3]


@pytest.fixture(name="states", scope="module")
def fixture_states():
    """States shared by the module, played once"""
    return np.array(_states())


@pytest.fixture(name="net", scope="module")
def fixture_net():
    """A ValueNet with random weights and biases, so no term hides behind a zero"""
    torch.manual_seed(5)
    net = T.ValueNet()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.endswith("bias"):
                p.normal_(0.0, 0.1)
    return net.eval()


def _torch_probs(net, states):
    feats, ids, _, allowed = trainset.encode_all(states)
    with torch.no_grad():
        logits = net(torch.from_numpy(feats), torch.from_numpy(ids.astype(np.int64)), torch.from_numpy(allowed))
    return torch.softmax(logits, -1).double().numpy()


def test_torch_matches_reference(net, states):
    model = T.export(net)
    weights.check(model)
    got = _torch_probs(net, states)
    for i, arr in enumerate(states):
        feats, ids, slot_map = trainset.encode_all(arr[None])[:3]
        want = inference.reference(model, feats[0], ids[0], slot_map[0])
        assert np.allclose(got[i], want, atol=TOL), (i, got[i], want)


def test_export_round_trips(net, tmp_path):
    path = tmp_path / "value.npz"
    weights.save(path, T.export(net, {"note": "test"}))
    loaded = weights.load(path)
    for k, v in T.export(net).params.items():
        assert np.array_equal(loaded.params[k], v)
    assert loaded.meta["train"] == {"note": "test"}


def test_allowed_is_mask_classes(states):
    feats, _, slot_maps, allowed = trainset.encode_all(states)
    for f, s, a in zip(feats, slot_maps, allowed):
        probs = np.ones(CLASSES, dtype=np.float32)
        inference.mask_classes(f, s, probs)
        assert np.array_equal(a, probs > 0) and a[0]


def test_split_is_by_scenario_and_about_a_tenth():
    seeds = np.arange(10**9, 10**9 + 20_000)
    val = trainset.is_val(seeds)
    assert np.array_equal(val, trainset.is_val(seeds))
    assert 0.08 < val.mean() < 0.12


def test_train_share_is_nested_whole_shards():
    paths = [f"{i}.npz" for i in range(40)]
    assert trainset.train_share(paths, 1.0) == paths
    assert trainset.train_share(paths, 0.25) == paths[:10]
    assert trainset.train_share(paths, 0.05) == paths[:2] and trainset.train_share(paths, 0.001) == paths[:1]
    with pytest.raises(ValueError):
        trainset.train_share(paths, 0.0)


def test_soft_target_mixes_and_respects_the_mask():
    counts = np.array([[2, 6, 2, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 5]])
    outcome = np.array([1, 0])
    allowed = np.array([[True] * 7, [True, False, True, True, True, True, False]])
    target = trainset.soft_target(counts, outcome, allowed, 0.5)
    assert np.allclose(target.sum(1), 1.0)
    assert np.allclose(target[0], [0.1, 0.8, 0.1, 0, 0, 0, 0])
    assert target[1, 0] == pytest.approx(1.0) and not target[1, ~allowed[1]].any()


def _shard(tmp_path, states):
    """A shard of the states: battles by seed (both sides of the split present), made-up labels"""
    n = len(states)
    seeds = np.arange(10**9, 10**9 + 400)
    val_seed = int(seeds[trainset.is_val(seeds)][0])
    train_seed = int(seeds[~trainset.is_val(seeds)][0])
    seed = np.where(np.arange(n) % 3 == 0, val_seed, train_seed)
    rng = np.random.default_rng(0)
    _, _, _, allowed = trainset.encode_all(states)
    outcome = np.array([rng.choice(np.flatnonzero(a)) for a in allowed], dtype=np.int8)
    counts = (rng.integers(0, 5, (n, CLASSES)) * allowed).astype(np.int32)
    counts[np.arange(n), outcome] += 1
    data = {
        "states": states.astype(np.int32), "counts": counts, "visits": np.zeros((n, 11), dtype=np.int32),
        "mask": np.full(n, 3, dtype=np.int32), "decision": np.arange(n, dtype=np.int16), "outcome": outcome,
        "seed": seed.astype(np.int64), "split": np.zeros(n, dtype=np.int8),
    }
    meta = {"format": SHARD_FORMAT, "layout_hash": layout_hash(),
            "engine_hash": source_hash(weights.ENGINE_DIRS)}
    path = str(tmp_path / f"{10**9}.npz")
    write_shard(path, data, meta)
    return path, val_seed


def test_stream_splits_rows_and_a_training_pass_runs(states, tmp_path):
    path, val_seed = _shard(tmp_path, states)
    train_rows = sum(b[0].shape[0] for b in T.ShardStream([path], False, 8, 0.5))
    val_rows = sum(b[0].shape[0] for b in T.ShardStream([path], True, 8, 0.5))
    assert val_rows == (np.arange(len(states)) % 3 == 0).sum() and train_rows + val_rows == len(states)
    assert (trainset.load_rows(path, True)["seed"] == val_seed).all()
    net, history = T.train([path], [path], train_rows, epochs=2, batch=8, workers=0, seed=1, log=lambda s: None)
    assert len(history) == 2 and all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_ce"]) for h in history)
    weights.check(T.export(net.cpu()))


def test_gate_scores():
    outcome = np.array([0, 1, 1, 3])
    exact = np.eye(CLASSES)[outcome]
    rows = {"rollouts": (np.full((4, CLASSES), 1) + 15 * exact).astype(np.int32), "outcome": outcome,
            "seed": np.array([1, 1, 2, 3]), "split": np.zeros(4, dtype=np.int8)}
    s = gate.score(exact, rows)
    assert s["net_brier"] == 0 and s["net_value"] == pytest.approx(0) and s["roll_brier"] > 0
    assert s["brier_diff"][0] < 0 and s["battles"] == 3 and s["calibrated"]
    b, v = gate.errors(np.full((1, CLASSES), 1 / CLASSES), np.array([2]))
    assert b[0] == pytest.approx((6 / 7 - 1) ** 2)
    assert v[0] == pytest.approx((trainset.CLASS_VALUES.mean() - 0.57) ** 2)
    assert "| All | 3 | 4 |" in gate.report({"All": s}, "test")
