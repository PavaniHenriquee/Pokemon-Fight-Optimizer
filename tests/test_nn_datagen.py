"""NeuralNetwork/datagen.py: shards round-trip, a wrong layout is refused, labels add up, runs repeat. The
compiled run on pinned workers is `python -m NeuralNetwork.make_data bringup --minutes 1`."""
import json
import numpy as np
import pytest
from Models.constants import _POK_CURRENT_HP, _POK_ID, _POK_MAX_HP
from Models.idx_const import FIELD_LEN, POK_LEN
from NeuralNetwork import datagen, make_data, make_model
from NeuralNetwork.scenarios import SPLITS, load_bench_set, scenario_battle
from NeuralNetwork.weights import CLASSES
from SearchEngine.models import N_SLOTS, GameState

SEED = datagen.DATA_SEED + 3  # a 4-Pokemon team against Barry 1-T, short battles
ITERATIONS = 10


@pytest.fixture(autouse=True)
def _keep_all(monkeypatch):
    """The 32 rollouts of nearly_decided aren't what these tests are about"""
    monkeypatch.setattr(datagen, "nearly_decided", lambda scn, seed: False)


def _run(tmp_path, mode, count=2, first=SEED):
    stats = datagen.run_shard(str(tmp_path), first, count, mode, "Roark", ITERATIONS)
    return stats, datagen.read_shard(str(tmp_path / f"{first}.npz"))


def test_outcome_classes():
    assert datagen.outcome_class(0, 3) == 0
    assert [datagen.outcome_class(1, d) for d in range(6)] == [1, 2, 3, 4, 5, 6]


def test_search_shard_round_trips_and_adds_up(tmp_path):
    stats, shard = _run(tmp_path, "search")
    n = stats["states"]
    assert stats["battles"] == 2 and n > 0
    assert shard["states"].shape == (n, 12 * POK_LEN + FIELD_LEN) and shard["states"].dtype == np.int32
    assert shard["counts"].shape == (n, CLASSES) and shard["visits"].shape == (n, N_SLOTS)
    # The chosen action is the most visited, its iterations are the counts, all of them add up
    assert (shard["visits"].sum(axis=1) == ITERATIONS).all()
    assert (shard["counts"].sum(axis=1) == shard["visits"].max(axis=1)).all()
    for mask, visits in zip(shard["mask"], shard["visits"]):
        assert mask & (mask - 1)  # only real choices are kept
        assert all(mask >> s & 1 for s in np.flatnonzero(visits))  # only valid actions were searched
    assert set(shard["seed"]) <= {SEED, SEED + 1} and (shard["split"] == SPLITS.index("Roark")).all()
    for seed in set(shard["seed"]):
        rows = shard["seed"] == seed
        assert len(set(shard["outcome"][rows])) == 1  # one battle, one real outcome
        assert (np.diff(shard["decision"][rows]) > 0).all()
    meta = shard["meta"]
    assert meta["mode"] == "search" and meta["iterations"] == ITERATIONS and meta["states"] == n


def test_bringup_labels_are_16_rollouts(tmp_path):
    stats, shard = _run(tmp_path, "bringup", count=1)
    assert stats["states"] > 0
    assert (shard["counts"].sum(axis=1) == datagen.LABEL_ROLLOUTS).all()
    assert not shard["visits"].any() and shard["meta"]["iterations"] == 0
    _check_dead_counts(shard)


def _check_dead_counts(shard):
    """Each row's dead_counts add up to the deaths in its won outcome classes (class 1 + d is a win with d
    dead), and no slot died in more wins than had a death"""
    assert shard["dead_counts"].shape == (len(shard["states"]), datagen.MY_SLOTS)
    deaths = (shard["counts"][:, 1:] * np.arange(CLASSES - 1)).sum(axis=1)
    assert (shard["dead_counts"].sum(axis=1) == deaths).all()
    assert (shard["dead_counts"] <= shard["counts"][:, 2:].sum(axis=1, keepdims=True)).all()


def test_rows_keep_who_died(tmp_path):
    """dead_mask is the battle's: the same on all its rows, only slots the team has, a win's as many bits as
    its deaths, a loss everyone (none of these battles is cut off)"""
    stats, shard = _run(tmp_path, "search")
    assert shard["dead_mask"].shape == (stats["states"],)
    assert stats["capped"] == 0 and shard["meta"]["capped"] == 0
    for seed in set(shard["seed"]):
        rows = shard["seed"] == seed
        masks = set(shard["dead_mask"][rows].tolist())
        assert len(masks) == 1
        mask = masks.pop()
        team = len(datagen.data_scenario(int(seed), "Roark")["my_team"])
        outcome = int(shard["outcome"][rows][0])
        assert 0 <= mask < 1 << team
        if outcome:
            assert bin(mask).count("1") == outcome - 1
        else:
            assert mask == (1 << team) - 1
    _check_dead_counts(shard)


def test_a_shard_repeats_exactly(tmp_path):
    _, a = _run(tmp_path / "a", "search")
    _, b = _run(tmp_path / "b", "search")
    for k in ("states", "counts", "dead_counts", "visits", "mask", "decision", "outcome", "dead_mask",
              "seed"):
        assert np.array_equal(a[k], b[k]), k


def test_a_shard_of_another_format_is_refused(tmp_path):
    path = str(tmp_path / "old.npz")
    datagen.write_shard(path, {"seed": np.zeros(0, dtype=np.int64)}, {"format": 1})
    with pytest.raises(datagen.ShardMismatch, match="format"):
        datagen.read_shard(path)


def test_wrong_layout_is_refused(tmp_path):
    _run(tmp_path, "bringup", count=1)
    path = str(tmp_path / f"{SEED}.npz")
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files if k != "meta"}
        meta = json.loads(str(f["meta"]))
    meta["layout_hash"] = "not this one"
    datagen.write_shard(path, data, meta)
    with pytest.raises(datagen.ShardMismatch):
        datagen.read_shard(path)
    meta["layout_hash"], meta["engine_hash"] = datagen.layout_hash(), "old engine"
    datagen.write_shard(path, data, meta)
    with pytest.warns(UserWarning, match="engine changed"):
        datagen.read_shard(path)


def test_existing_shards_and_the_deadline_skip(tmp_path):
    (tmp_path / f"{SEED}.npz").write_bytes(b"")
    assert datagen.run_shard(str(tmp_path), SEED, 1, "search", "Roark", ITERATIONS) is None
    assert datagen.run_shard(str(tmp_path), SEED + 1, 1, "search", "Roark", ITERATIONS, deadline=0) is None
    assert not (tmp_path / f"{SEED + 1}.npz").exists()


def test_bench_scenarios_and_nearly_decided_ones_are_dropped(tmp_path, monkeypatch):
    bench = load_bench_set()
    scn = next(iter(bench["roark"].values()))
    monkeypatch.setattr(datagen, "data_scenario", lambda seed, split: scn)
    stats, shard = _run(tmp_path / "bench", "bringup", count=2)
    assert stats["dropped_bench"] == 2 and stats["battles"] == 0 and len(shard["states"]) == 0
    monkeypatch.setattr(datagen, "nearly_decided", lambda scn, seed: True)
    monkeypatch.setattr(datagen, "_bench_keys", lambda: set())
    stats, _ = _run(tmp_path / "decided", "bringup", count=2)
    assert stats["dropped_decided"] == 2 and stats["battles"] == 0


def test_a_bench_team_with_other_worths_is_still_dropped(tmp_path, monkeypatch):
    scn = next(iter(load_bench_set()["roark"].values()))
    other = dict(scn, my_team=[dict(p, worth=p["worth"] + 1) for p in scn["my_team"]])
    monkeypatch.setattr(datagen, "data_scenario", lambda seed, split: other)
    stats, _ = _run(tmp_path, "bringup", count=1)
    assert stats["dropped_bench"] == 1 and stats["battles"] == 0


class _ConstantNet:
    """A network that rates every position the same"""
    @staticmethod
    def leaf_value(_battle_array):
        return 0.37, 0.5, 0.25


class _GreedyNet:
    """A network that rates a position by the foe's HP lost, so its search ends battles quickly"""
    @staticmethod
    def leaf_value(battle_array):
        foe = battle_array[6 * POK_LEN:12 * POK_LEN].reshape(6, POK_LEN)
        live = foe[:, _POK_ID] != 0
        share = np.maximum(foe[live, _POK_CURRENT_HP], 0).sum() / foe[live, _POK_MAX_HP].sum()
        return 1.0 - share, 1.0 - share, 0.0


def test_q_is_the_mean_backed_up_value_per_root_action():
    """3 iterations try 3 root actions once each, one turn deep (no battle ends there), so each visited
    slot's q is the network's 0.37 and the others' 0"""
    state = GameState(scenario_battle(datagen.data_scenario(SEED, "Roark")))
    _, counts, visits, dead_counts, q = datagen.search_counts(state, 3, _ConstantNet())
    assert q.dtype == np.float32 and q.shape == (N_SLOTS,)
    assert (visits == (q > 0)).all() and visits.sum() == 3
    assert np.allclose(q[visits > 0], 0.37)
    assert not counts.any() and not dead_counts.any()


def test_search_shards_keep_q(tmp_path):
    stats, shard = _run(tmp_path, "search")
    q = shard["q"]
    assert q.shape == (stats["states"], N_SLOTS) and q.dtype == np.float32
    assert not q[shard["visits"] == 0].any()
    assert ((q >= 0) & (q <= 1)).all()
    assert shard["meta"]["format"] == datagen.SHARD_FORMAT and shard["meta"]["weights_hash"] is None


def test_a_network_run_keeps_no_class_counts(tmp_path, monkeypatch):
    weights = tmp_path / "value.npz"
    weights.write_bytes(b"some weights")
    monkeypatch.setattr(datagen, "_net", lambda path: _GreedyNet())
    stats = datagen.run_shard(str(tmp_path / "run"), SEED, 1, "search", "Roark", ITERATIONS,
                              weights=str(weights))
    shard = datagen.read_shard(str(tmp_path / "run" / f"{SEED}.npz"))
    assert stats["battles"] == 1 and stats["states"] > 0
    assert not shard["counts"].any() and not shard["dead_counts"].any()
    assert (shard["visits"].sum(axis=1) == ITERATIONS).all()
    assert not shard["q"][shard["visits"] == 0].any() and shard["q"].max() > 0
    assert shard["meta"]["weights_hash"] == datagen.weights_hash(str(weights))


def test_a_format_2_shard_still_reads(tmp_path):
    path = str(tmp_path / "old.npz")
    datagen.write_shard(path, {"seed": np.zeros(0, dtype=np.int64)},
                        {"format": 2, "layout_hash": datagen.layout_hash(),
                         "engine_hash": datagen.source_hash(datagen.ENGINE_DIRS)})
    shard = datagen.read_shard(path)
    assert shard["meta"]["format"] == 2 and "q" not in shard


def test_a_run_resumes_only_with_the_same_weights(tmp_path):
    check_run = make_data._check_run  # pylint: disable=protected-access
    settings = {"mode": "search", "model": "who_all", "weights_hash": "a"}
    check_run(str(tmp_path), settings)
    check_run(str(tmp_path), dict(settings))
    with pytest.raises(SystemExit, match="Use another --name"):
        check_run(str(tmp_path), dict(settings, weights_hash="b"))
    assert make_data.run_name("search", "all", 1000, "who_all") == "search_all_1000_who_all"
    assert make_data.run_name("search", "all", 1000) == "search_all_1000"


def test_lam_below_1_refuses_a_network_run(tmp_path, monkeypatch):
    monkeypatch.setattr(datagen, "DATA_DIR", str(tmp_path))
    for name, settings in (("rollouts", {"mode": "search"}), ("network", {"mode": "search", "model": "m"})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(json.dumps(settings), encoding="utf-8")
    make_model.check_lam(["rollouts", "network"], 1.0)
    make_model.check_lam(["rollouts"], 0.5)
    with pytest.raises(SystemExit, match="network"):
        make_model.check_lam(["rollouts", "network"], 0.5)


def test_data_scenarios_are_seeded_and_spread_over_splits():
    assert datagen.data_scenario(SEED, "Roark") == datagen.data_scenario(SEED, "Roark")
    assert [datagen.data_scenario(datagen.DATA_SEED + i, "all")["split"] for i in range(9)] == [
        SPLITS[(datagen.DATA_SEED + i) % len(SPLITS)] for i in range(9)
    ]
    assert all(datagen.data_scenario(datagen.DATA_SEED + i, "Wake")["split"] == "Wake" for i in range(5))
