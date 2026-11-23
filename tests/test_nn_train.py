"""NeuralNetwork/train.py, trainset.py and gate.py: the torch network is inference.reference, its export
loads, the split is by scenario, targets respect the class mask, a training pass runs on a shard and Gate 1
scores what it should. Skipped without torch (requirements-train.txt)."""
import importlib
import itertools
import numpy as np
import pytest
from NeuralNetwork import gate, inference, trainset, weights
from Models.constants import _POK_CURRENT_HP, _POK_ID, _POK_WORTH
from Models.idx_const import POK_LEN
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
        logits, who = net(torch.from_numpy(feats), torch.from_numpy(ids.astype(np.int64)),
                          torch.from_numpy(allowed))
    return torch.softmax(logits, -1).double().numpy(), who.double().numpy()


def test_torch_matches_reference(net, states):
    model = T.export(net)
    weights.check(model)
    got, got_who = _torch_probs(net, states)
    for i, arr in enumerate(states):
        feats, ids, slot_map = trainset.encode_all(arr[None])[:3]
        want, want_who = inference.reference(model, feats[0], ids[0], slot_map[0])
        assert np.allclose(got[i], want, atol=TOL), (i, got[i], want)
        assert np.allclose(got_who[i], want_who, atol=TOL), (i, got_who[i], want_who)


def test_who_nll_matches_brute_force():
    """-log of exp(sum of the dead ones' logits) over the same sum for every set of that size, on wins only"""
    rng = np.random.default_rng(6)
    n = 200
    who = rng.normal(0.0, 2.0, (n, 6))
    alive = rng.random((n, 6)) < 0.7
    died = alive & (rng.random((n, 6)) < 0.4)
    won = rng.random(n) < 0.6
    want = np.zeros(n)
    for r in range(n):
        live = [s for s in range(6) if alive[r, s]]
        dead = [s for s in live if died[r, s]]
        if not won[r]:
            continue
        total = sum(np.exp(who[r, list(S)].sum()) for S in itertools.combinations(live, len(dead)))
        want[r] = -(who[r, dead].sum() - np.log(total))
    got = T.who_nll(*(torch.from_numpy(a) for a in (who, alive, died, won)))
    assert float(got) == pytest.approx(want.mean(), abs=1e-6)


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
    exists = states[:, np.arange(6) * POK_LEN + _POK_ID] != 0
    fainted = exists & (states[:, np.arange(6) * POK_LEN + _POK_CURRENT_HP] <= 0)
    dead_mask = trainset.bits(np.where((outcome > 0)[:, None], fainted, exists)).astype(np.int8)
    data = {
        "states": states.astype(np.int32), "counts": counts, "visits": np.zeros((n, 11), dtype=np.int32),
        "mask": np.full(n, 3, dtype=np.int32), "decision": np.arange(n, dtype=np.int16), "outcome": outcome,
        "seed": seed.astype(np.int64), "split": np.zeros(n, dtype=np.int8), "dead_mask": dead_mask,
        "dead_counts": np.zeros((n, 6), dtype=np.int32),
    }
    meta = {"format": SHARD_FORMAT, "layout_hash": layout_hash(),
            "engine_hash": source_hash(weights.ENGINE_DIRS)}
    path = str(tmp_path / f"{10**9}.npz")
    write_shard(path, data, meta)
    return path, val_seed


def test_stream_splits_rows_and_a_training_pass_runs(states, tmp_path):
    path, val_seed = _shard(tmp_path, states)
    train_rows = sum(b["feats"].shape[0] for b in T.ShardStream([path], False, 8, 0.5))
    val_rows = sum(b["feats"].shape[0] for b in T.ShardStream([path], True, 8, 0.5))
    assert val_rows == (np.arange(len(states)) % 3 == 0).sum() and train_rows + val_rows == len(states)
    assert (trainset.load_rows(path, True)["seed"] == val_seed).all()
    net, history = T.train([path], [path], train_rows, epochs=2, batch=8, workers=0, seed=1, log=lambda s: None)
    keys = ("train_loss", "val_ce", "val_who", "val_value")
    assert len(history) == 2 and all(np.isfinite(h[k]) for h in history for k in keys)
    weights.check(T.export(net.cpu()))


def test_a_weighted_epoch_draws_each_shard_about_its_passes():
    paths = ["a.npz", "b.npz", "c.npz"]
    repeats = [2.0, 0.5, 1.25]
    epochs = [T.epoch_order(paths, repeats, (0, e)) for e in range(2000)]
    assert T.epoch_order(paths, repeats, (0, 7)) == epochs[7]  # every worker draws the same list
    assert all(o.count("a.npz") == 2 and 1 <= o.count("c.npz") <= 2 for o in epochs)
    for path, r in zip(paths, repeats):
        assert np.mean([o.count(path) for o in epochs]) == pytest.approx(r, abs=0.04)


def test_folder_repeats_weight_the_folders_and_keep_the_epoch(states, tmp_path):
    make_model = importlib.import_module("NeuralNetwork.make_model")
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    old = _shard(tmp_path / "old", states)[0]
    new = _shard(tmp_path / "new", states[:len(states) // 2])[0]
    paths = [old, new]
    repeats = make_model.folder_repeats(paths, ["old", "new"], [0.25, 1.0])
    rows = [trainset.count_rows([p])[0] for p in paths]
    assert repeats[1] / repeats[0] == pytest.approx(4.0)
    assert sum(r * n for r, n in zip(repeats, rows)) == pytest.approx(sum(rows))
    with pytest.raises(SystemExit):
        make_model.folder_repeats(paths, ["old", "new"], [1.0])
    with pytest.raises(SystemExit):
        make_model.folder_repeats(paths, ["old", "new"], [1.0, 0.0])
    net, history = T.train(paths, paths, sum(rows), epochs=1, batch=8, workers=0, seed=1, log=lambda s: None,
                           repeats=repeats)
    assert len(history) == 1 and np.isfinite(history[0]["train_loss"])
    weights.check(T.export(net.cpu()))


def test_real_values_price_the_dead_by_worth(states):
    """A loss 0, a clean win 1, a win with deaths 1 less the step and each fainted one's worth, floored"""
    arr = states[0].copy()
    worths = [40, 100, 250, 0, 0, 0]
    for i, w in enumerate(worths):
        arr[i * POK_LEN + _POK_WORTH] = w
    rows = np.repeat(arr[None], 5, 0)
    outcome = np.array([0, 1, 2, 3, 2])
    dead_mask = np.array([7, 0, 1, 0b11, 0b100])
    got = trainset.real_values(rows, outcome, dead_mask)
    assert np.allclose(got, [0.0, 1.0, 0.9 - 0.33 * 0.4, 0.9 - 0.33 * 1.4, max(0.05, 0.9 - 0.33 * 2.5)])


def test_gate_scores():
    """A network that knows the outcome scores 0, noisy rollouts worse, and the death Brier counts the
    Pokemon alive at the state only"""
    outcome = np.array([0, 1, 1, 3])
    exact = np.eye(CLASSES)[outcome]
    real = np.array([0.0, 1.0, 1.0, 0.3])
    alive = np.zeros((4, 6), dtype=bool)
    alive[:, :3] = True
    died = np.zeros((4, 6), dtype=bool)
    died[3, :2] = True
    rows = {"rollouts": (np.full((4, CLASSES), 1) + 15 * exact).astype(np.int32), "outcome": outcome,
            "seed": np.array([1, 1, 2, 3]), "split": np.zeros(4, dtype=np.int8), "real_value": real,
            "roll_value": real + 0.2, "roll_dead": np.full((4, 6), 0.5), "alive": alive, "died": died}
    s = gate.score({"probs": exact, "value": real.copy(), "dead": died.astype(np.float64)}, rows)
    assert s["net_brier"] == 0 and s["net_value"] == 0 and s["roll_brier"] > 0
    assert s["roll_value"] == pytest.approx(0.04) and s["net_death"] == 0
    assert s["roll_death"] == pytest.approx(0.25)
    assert s["brier_diff"][0] < 0 and s["value_diff"][0] < 0 and s["battles"] == 3 and s["calibrated"]
    one = {"outcome": np.array([2]), "real_value": np.array([0.2]),
           "alive": np.array([[True] * 2 + [False] * 4]), "died": np.zeros((1, 6), dtype=bool)}
    b, v, d = gate.errors(np.full((1, CLASSES), 1 / CLASSES), np.array([0.5]), np.full((1, 6), 0.5), one)
    assert b[0] == pytest.approx((6 / 7 - 1) ** 2) and v[0] == pytest.approx(0.09)
    assert np.allclose(d, [0.25, 0.25])
    assert "| All | 3 | 4 |" in gate.report({"All": s}, "test")


def test_gate_scored_per_shard_is_held_out_plus_the_network(net, states, tmp_path):
    path, _ = _shard(tmp_path, states)
    n_val = len(trainset.load_rows(path, True)["seed"])
    (tmp_path / gate.CACHE).mkdir()
    np.savez_compressed(tmp_path / gate.CACHE / f"{10**9}.npz",
                        counts=np.arange(n_val * CLASSES, dtype=np.int32).reshape(n_val, CLASSES),
                        values=np.linspace(0, 1, n_val), dead=np.full((n_val, 6), 0.25))
    weights.save(tmp_path / "value.npz", T.export(net))
    w, dims = inference.load_net(tmp_path / "value.npz")
    rows = gate.held_out([path])
    out, scored = gate.held_out_scored([path], w, dims)
    want = inference.network_outputs(rows["states"], w, dims)
    for got, expected in zip((out["probs"], out["value"], out["dead"]), want):
        assert np.array_equal(got, expected)
    assert set(scored) == set(rows) - {"states"} | {"real_value", "alive", "died"}
    assert all(np.array_equal(scored[k], rows[k]) for k in rows if k != "states")
    real = trainset.real_values(rows["states"], rows["outcome"], rows["dead_mask"])
    assert np.array_equal(scored["real_value"], real)
