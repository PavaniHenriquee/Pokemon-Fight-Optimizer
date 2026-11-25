"""NeuralNetwork/loop.py (NN_PLAN Step 8): the seeds, the window, the keep rule, Gate 3, resuming at the stage
that didn't end, the decision with its report and measurements row; gate.quiet_runs and onpolicy_calibration.
The real run is `python -m NeuralNetwork.loop`."""
import importlib
import json
import os
import numpy as np
import pytest
from Models.constants import _POK_CURRENT_HP
from Models.idx_const import FIELD_LEN, POK_LEN
from NeuralNetwork import datagen, gate, loop, trainset, weights
from NeuralNetwork.arena import QUIET_RUN
from NeuralNetwork.inference import load_net
from NeuralNetwork.scenarios import load_bench_set, scenario_battle

SMALL = "Roark-012"  # one of mine against Dawn 1-P's one, as in test_nn_arena.py
GENS = [(f"loop_gen{k}", 4_000_000) for k in range(1, 5)]
IDS = [f"s{i}" for i in range(100)]


def _battles(values, stalls=0):
    """{scenario: battle} with these values, the first `stalls` of them stalled"""
    return {sid: {"value": float(v), "win": int(v > 0), "dead": 0, "worth_lost": 0, "decisions": 10,
                  "searched": 9, "iterations": 9 * 2500, "stops": 0, "search_s": 1.0, "wall_s": 1.0,
                  "capped": 0, "longest_quiet": QUIET_RUN if i < stalls else 0}
            for i, (sid, v) in enumerate(zip(IDS, values))}


def _noisy(mean, seed):
    return np.clip(np.random.default_rng(seed).normal(mean, 0.3, len(IDS)), 0, 1)


def test_generation_seeds_are_apart():
    assert loop.generation_seed(1) == 1_110_000_000
    assert loop.generation_seed(1) > datagen.DATA_SEED + 2_000_000  # search_all_1000 used about 1.2M seeds
    assert all(loop.generation_seed(k) + 1_000_000 < loop.generation_seed(k + 1) for k in range(1, 50))


def test_the_window_holds_the_base_and_the_newest_10m():
    base = loop.BASE
    assert loop.window(GENS[:1], True) == [base, "loop_gen1"]
    assert loop.window(GENS[:2], True) == [base, "loop_gen1", "loop_gen2"]
    assert loop.window(GENS[:3], False) == ["loop_gen1", "loop_gen2", "loop_gen3"]
    assert loop.window(GENS, False) == ["loop_gen2", "loop_gen3", "loop_gen4"]  # the newest three hold 12M
    assert [name for name, _ in loop.candidates(2, GENS[:2], True)] == ["loop_gen2"]
    third = loop.candidates(3, GENS[:3], True)
    assert [name for name, _ in third] == ["loop_gen3", "loop_gen3_nobase"]
    assert third[0][1] == [base] + third[1][1]
    assert [name for name, _ in loop.candidates(4, GENS, False)] == ["loop_gen4"]


def test_the_keep_rule():
    best = _battles(_noisy(0.6, 1), stalls=10)
    better = _battles([b["value"] + 0.02 for b in best.values()], stalls=10)
    assert loop.keep_rule(better, best, 5.0, 5.0, IDS)[0]
    worse = _battles([b["value"] - 0.02 for b in best.values()], stalls=10)
    assert not loop.keep_rule(worse, best, 5.0, 5.0, IDS)[0]
    keep, details = loop.keep_rule(_battles([b["value"] + 0.02 for b in best.values()], stalls=40), best,
                                   5.0, 5.0, IDS)
    assert not keep and not details["checks"]["stalls"]  # 30 more stalls of 100 is significant
    assert loop.keep_rule(_battles([b["value"] + 0.02 for b in best.values()], stalls=11), best, 5.0, 5.0,
                          IDS)[0]  # one more isn't
    assert not loop.keep_rule(better, best, 5.0 + loop.CAL_SLACK + 0.5, 5.0, IDS)[0]
    assert loop.keep_rule(better, best, 5.0 + loop.CAL_SLACK - 0.5, 5.0, IDS)[0]


def test_gate_3_needs_a_significant_gain():
    earlier = _battles(_noisy(0.6, 2))
    assert loop.gate3(_battles([b["value"] + 0.05 for b in earlier.values()]), earlier, IDS)[0]
    assert not loop.gate3(_battles(_noisy(0.6, 3)), earlier, IDS)[0]


def test_a_stopped_generation_resumes_at_its_stage(tmp_path):
    calls = []

    def stage(name):
        def run(_state, _gen):
            calls.append(name)
            if name == "arena" and calls.count("arena") == 1:
                raise RuntimeError("killed")
        return run

    stages = {name: stage(name) for name in loop.STAGES}
    state = loop.load_state(str(tmp_path))
    gen = loop.new_generation(state)
    assert (gen["k"], gen["player"], gen["first_seed"]) == (1, loop.FIRST_MODEL, loop.generation_seed(1))
    with pytest.raises(RuntimeError):
        loop.run_generation(state, gen, stages, str(tmp_path), lambda msg: None)
    state = loop.load_state(str(tmp_path))
    assert state["generations"][-1]["done"] == ["data", "train", "gate1", "calibration"]
    loop.run_generation(state, state["generations"][-1], stages, str(tmp_path), lambda msg: None)
    assert calls == ["data", "train", "gate1", "calibration", "arena", "arena", "decide"]
    assert loop.load_state(str(tmp_path))["generations"][-1]["done"] == list(loop.STAGES)


class _FakeArena(loop.Stages):
    def __init__(self, loop_dir, battles):
        super().__init__(loop_dir, 7.0, 8, lambda msg: None)
        self.battles = battles

    def arena_battles(self, models):
        return {m: self.battles[m] for m in dict.fromkeys(models)}


def _decided(tmp_path, monkeypatch, battles, k, best, generations):
    """Stages.decide on generation k with fake arena battles, the measurements row in a copy"""
    doc = tmp_path / "NN_MEASUREMENTS.md"
    doc.write_text("# Measurements\n", encoding="utf-8")
    monkeypatch.setattr(loop, "_MEASUREMENTS", str(doc))
    state = {"best": best, "base_in": True, "stopped": None, "generations": generations}
    cands = [{"name": f"loop_gen{k}", "data": [loop.BASE]}, {"name": f"loop_gen{k}_nobase", "data": []}]
    gen = {"k": k, "player": best, "data": f"loop_gen{k}", "states": 4_000_000, "battles": 300_000,
           "started": "2026-11-21T22:00:00", "done": [], "candidates": cands,
           "calibration": {m: {"error": 3.0, "states": 10, "battles": 2, "quiet": [("0", 10, 70.0, 68.0)]}
                           for m in [c["name"] for c in cands] + [best]}}
    generations.append(gen)
    _FakeArena(str(tmp_path / "loop"), battles).decide(state, gen)
    return state, gen, doc.read_text(encoding="utf-8")


def test_decide_picks_keeps_and_goes_on(tmp_path, monkeypatch):
    """Generation 3: the candidate without the base wins, so the base is out; it beats the player, so it's
    kept; it's ahead of the best two generations before, so the loop goes on"""
    gen1 = _battles(_noisy(0.6, 4))
    battles = {"loop_gen1": gen1, "loop_gen2": _battles([v["value"] + 0.01 for v in gen1.values()]),
               "loop_gen3": _battles([v["value"] + 0.02 for v in gen1.values()]),
               "loop_gen3_nobase": _battles([v["value"] + 0.05 for v in gen1.values()]),
               loop.FIRST_MODEL: _battles(_noisy(0.5, 5))}
    state, gen, doc = _decided(tmp_path, monkeypatch, battles, 3, "loop_gen2",
                               [{"k": 1, "best_after": "loop_gen1"}, {"k": 2, "best_after": "loop_gen2"}])
    assert gen["chosen"] == "loop_gen3_nobase" and not state["base_in"]
    assert gen["kept"] and state["best"] == gen["best_after"] == "loop_gen3_nobase"
    assert gen["gate3"]["against"] == "loop_gen1" and gen["gate3"]["go_on"] and not state["stopped"]
    assert (tmp_path / "loop" / "gen3" / "report.md").exists()
    assert "## Step 8, the loop's generations" in doc and "| 3 | " in doc and "loop_gen3_nobase" in doc


def test_decide_stops_when_nothing_was_kept_in_two_generations(tmp_path, monkeypatch):
    player = _battles(_noisy(0.6, 6))
    worse = _battles([v["value"] - 0.05 for v in player.values()])
    battles = {loop.FIRST_MODEL: player, "loop_gen2": worse, "loop_gen2_nobase": worse}
    state, gen, doc = _decided(tmp_path, monkeypatch, battles, 2, loop.FIRST_MODEL,
                               [{"k": 1, "best_after": loop.FIRST_MODEL}])
    assert not gen["kept"] and state["best"] == loop.FIRST_MODEL and state["base_in"]
    assert not gen["gate3"]["go_on"] and "Gate 3 after generation 2" in str(state["stopped"])
    assert doc.count("| 2 | ") == 1 and "stop" in doc


def test_the_arena_set_is_the_contested_set_then_the_extra(monkeypatch):
    scenarios = importlib.import_module("NeuralNetwork.scenarios")
    split = {s: {f"{s}-{i}": {"n": i} for i in range(2)} for s in ("a", "b")}
    monkeypatch.setattr(scenarios, "SPLITS", ("A", "B"))
    monkeypatch.setattr(scenarios, "load_contested_set", lambda: split)
    monkeypatch.setattr(scenarios, "load_contested_extra",
                        lambda: {s: {f"x{k}": v for k, v in d.items()} for s, d in split.items()})
    assert list(loop.arena_scenarios()) == ["a-0", "a-1", "b-0", "b-1", "xa-0", "xa-1", "xb-0", "xb-1"]


def test_the_arena_plays_only_what_isnt_cached_with_the_whole_sets_seeds(tmp_path, monkeypatch):
    arena = importlib.import_module("NeuralNetwork.arena")
    ids = ["s0", "s1", "s2", "s3"]
    monkeypatch.setattr(loop, "arena_scenarios", lambda: {sid: {"id": sid} for sid in ids})
    calls = []

    def fake_play_all(scenarios, agents, _workers, _first_seed, _progress, seeds):
        calls.append((sorted(a.name for a in agents), [(sid, seeds[sid]) for sid in scenarios]))
        return {(sid, a.name): {"seed": seeds[sid]} for sid in scenarios for a in agents}

    monkeypatch.setattr(arena, "play_all", fake_play_all)
    cache = tmp_path / "loop" / "arena"
    cache.mkdir(parents=True)
    old = {"s0": {"seed": loop.ARENA_SEED}, "s1": {"seed": loop.ARENA_SEED + 1}}
    for model in ("a", "b"):
        (cache / f"{model}.json").write_text(json.dumps({"battles": old}), encoding="utf-8")
    stages = loop.Stages(str(tmp_path / "loop"), 7.0, 2, lambda msg: None)
    out = stages.arena_battles(["a", "b", "c"])
    seed = loop.ARENA_SEED
    assert calls == [(["a", "b"], [("s2", seed + 2), ("s3", seed + 3)]),
                     (["c"], [(sid, seed + i) for i, sid in enumerate(ids)])]
    assert all(out[m][sid]["seed"] == seed + i for m in "abc" for i, sid in enumerate(ids))
    calls.clear()
    assert stages.arena_battles(["c", "a"]) == {"c": out["c"], "a": out["a"]} and not calls


def test_an_arena_model_at_other_iterations_plays_them_and_is_cached_apart(tmp_path, monkeypatch):
    """MODEL@N (NN_PLAN 8g): N iterations per decision with MODEL's weights, in its own cache file"""
    arena = importlib.import_module("NeuralNetwork.arena")
    monkeypatch.setattr(loop, "arena_scenarios", lambda: {"s0": {"id": "s0"}})
    agents = []

    def fake_play_all(scenarios, group, _workers, _first_seed, _progress, seeds):
        agents.extend(group)
        return {(sid, a.name): {"seed": seeds[sid]} for sid in scenarios for a in group}

    monkeypatch.setattr(arena, "play_all", fake_play_all)
    cache = tmp_path / "loop" / "arena"
    cache.mkdir(parents=True)
    (cache / "a.json").write_text(json.dumps({"battles": {"s0": {"seed": 0}}}), encoding="utf-8")
    out = loop.Stages(str(tmp_path / "loop"), 7.0, 2, lambda msg: None).arena_battles(["a@2000", "a"])
    weights_a = os.path.join(datagen.DATA_DIR, "models", "a", "value.npz")
    assert [(a.name, a.weights, a.iterations) for a in agents] == [("a@2000", weights_a, 2000)]
    assert out["a"]["s0"]["seed"] == 0 and out["a@2000"]["s0"]["seed"] == loop.ARENA_SEED
    assert json.loads((cache / "a@2000.json").read_text(encoding="utf-8"))["iterations"] == 2000
    assert loop.arena_model("a") == ("a", loop.ARENA_ITERATIONS)
    assert loop.arena_settings("a") == loop.arena_settings("a@2000") == {}


def test_an_arena_model_takes_search_settings():
    """MODEL@puct=0.3 (NN_PLAN 10b), alone or with an iteration count"""
    assert loop.arena_model("a@puct=0.3") == ("a", loop.ARENA_ITERATIONS)
    assert loop.arena_model("a@2000,c=0.1,puct=0.3") == ("a", 2000)
    assert loop.arena_settings("a@2000,c=0.1,puct=0.3") == {"c": 0.1, "puct": 0.3}
    assert loop.arena_settings("a@puct=1,even=0.25") == {"puct": 1.0, "even": 0.25}
    with pytest.raises(ValueError):
        loop.arena_settings("a@model=b")


def _gen(k, player, cands):
    """A generation that went through every stage"""
    return {"k": k, "player": player, "data": f"loop_gen{k}", "states": 4_000_000, "battles": 300_000,
            "started": "2026-11-21T22:00:00", "done": list(loop.STAGES),
            "candidates": [{"name": c, "data": [loop.BASE]} for c in cands],
            "calibration": {m: {"error": 3.0, "states": 10, "battles": 2, "quiet": [("0", 10, 70.0, 68.0)]}
                            for m in cands + [player]}}


def _redecided(tmp_path, monkeypatch, battles):
    """Two generations as last night left them (gen 2 not kept, the loop stopped), decided again"""
    doc = tmp_path / "NN_MEASUREMENTS.md"
    doc.write_text("# Measurements\n", encoding="utf-8")
    monkeypatch.setattr(loop, "_MEASUREMENTS", str(doc))
    gen1 = _gen(1, loop.FIRST_MODEL, ["loop_gen1"]) | {"chosen": "loop_gen1", "kept": True,
                                                         "best_after": "loop_gen1"}
    gen2 = _gen(2, "loop_gen1", ["loop_gen2"]) | {"chosen": "loop_gen2", "kept": False,
                                                    "best_after": "loop_gen1", "gate3": {"go_on": False}}
    state = {"best": "loop_gen1", "base_in": True, "stopped": "Gate 3 after generation 2",
             "generations": [gen1, gen2]}
    loop_dir = tmp_path / "loop"
    for k in (1, 2):
        (loop_dir / f"gen{k}").mkdir(parents=True)
        (loop_dir / f"gen{k}" / "report.md").write_text("first", encoding="utf-8")
    loop.redecide(state, _FakeArena(str(loop_dir), battles), str(loop_dir), lambda msg: None)
    return state, loop_dir, doc.read_text(encoding="utf-8")


def test_redecide_decides_again_and_keeps_the_first_decision(tmp_path, monkeypatch):
    first = _battles(_noisy(0.5, 7))
    battles = {loop.FIRST_MODEL: first, "loop_gen1": _battles([v["value"] + 0.05 for v in first.values()]),
               "loop_gen2": _battles([v["value"] + 0.10 for v in first.values()])}
    state, loop_dir, doc = _redecided(tmp_path, monkeypatch, battles)
    gen1, gen2 = state["generations"]
    assert gen1["kept"] and gen2["kept"] and state["best"] == "loop_gen2" and not state["stopped"]
    assert gen2["gate3"]["go_on"] and gen2["first_decision"]["kept"] is False
    assert gen2["first_decision"]["gate3"] == {"go_on": False} and gen2["scenarios"] == len(IDS)
    assert (loop_dir / "gen2" / "report_first.md").read_text(encoding="utf-8") == "first"
    assert "Arena: 100 scenarios" in (loop_dir / "gen2" / "report.md").read_text(encoding="utf-8")
    assert "## Step 8, the loop's generations on 100 arena scenarios" in doc
    assert doc.count("| 1 | ") == 1 and doc.count("| 2 | ") == 1
    assert loop.load_state(str(loop_dir))["best"] == "loop_gen2"


def test_redecide_stops_where_a_generations_player_is_no_longer_the_best(tmp_path, monkeypatch):
    first = _battles(_noisy(0.5, 8))
    battles = {loop.FIRST_MODEL: first, "loop_gen1": _battles([v["value"] - 0.05 for v in first.values()])}
    state, loop_dir, _ = _redecided(tmp_path, monkeypatch, battles)
    gen1, gen2 = state["generations"]
    assert not gen1["kept"] and state["best"] == loop.FIRST_MODEL
    assert "generation 2's data was played by loop_gen1" in state["stopped"]
    assert "first_decision" not in gen2 and not gen2["kept"]
    assert (loop_dir / "gen2" / "report.md").read_text(encoding="utf-8") == "first"
    assert loop.load_state(str(loop_dir))["stopped"] == state["stopped"]


def test_best_after():
    state = {"generations": [{"k": 1, "best_after": "a"}, {"k": 2}]}
    assert loop.best_after(state, 0) == loop.FIRST_MODEL
    assert loop.best_after(state, -1) == loop.FIRST_MODEL
    assert loop.best_after(state, 1) == "a"
    assert loop.best_after(state, 2) == loop.FIRST_MODEL  # generation 2 hasn't decided


def _states_with_foe_hp(hps):
    states = np.zeros((len(hps), 12 * POK_LEN + FIELD_LEN), dtype=np.int32)
    states[:, 6 * POK_LEN + _POK_CURRENT_HP] = hps
    return states


def test_quiet_runs_count_the_decisions_in_a_row_that_left_the_foe_hp():
    """Two battles, rows out of order: seed 1 decisions 0-3 with the foe at 100, 100, 90, 95 (a heal is quiet
    too), seed 2 decisions 0 and 2 at 50 and 50"""
    seeds = np.array([1, 2, 1, 1, 2, 1])
    decisions = np.array([3, 2, 0, 2, 0, 1])
    states = _states_with_foe_hp([95, 50, 100, 90, 50, 100])
    assert gate.quiet_runs(states, seeds, decisions).tolist() == [1, 1, 0, 0, 0, 1]


def test_onpolicy_calibration_adds_up(tmp_path):
    path = str(tmp_path / "net.npz")
    weights.save(path, weights.random_model(seed=3))
    seeds = [s for s in range(1, 400) if trainset.is_val(np.array([s]))[0]][:3]
    battle = scenario_battle(load_bench_set()["roark"][SMALL])
    n = 2 * len(seeds)
    data = {"states": np.repeat(battle[None], n, 0), "seed": np.repeat(np.array(seeds, dtype=np.int64), 2),
            "decision": np.tile(np.array([0, 1], dtype=np.int16), len(seeds)),
            "outcome": np.array([0, 0, 1, 1, 2, 2], dtype=np.int8), "dead_mask": np.zeros(n, dtype=np.int8),
            "split": np.zeros(n, dtype=np.int8), "counts": np.zeros((n, 7), dtype=np.int32)}
    shard = str(tmp_path / "1.npz")
    datagen.write_shard(shard, data, {"format": datagen.SHARD_FORMAT, "layout_hash": datagen.layout_hash(),
                                      "engine_hash": datagen.source_hash(datagen.ENGINE_DIRS)})
    cal = gate.onpolicy_calibration([shard], *load_net(path))
    assert cal["states"] == n and cal["battles"] == len(seeds)
    assert sum(g[2] for g in cal["deciles"]) == n and sum(g[1] for g in cal["quiet"]) == n
    assert [g[0] for g in cal["quiet"]] == ["0", "1-2"]  # the same state twice: the second row is quiet
    assert cal["error"] >= 0
    json.dumps(cal)  # it goes into state.json
