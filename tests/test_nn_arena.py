"""NeuralNetwork/arena.py and the bench set: the statistics, a tiny battle in this process, the stored set.
The compiled run on pinned workers is `python -m benchmarks.run baseline --smoke`."""
import json
import math
import pytest
from Models.constants import _POK_CURRENT_HP
from Models.idx_const import FIELD_LEN, POK_LEN
from NeuralNetwork import arena, weights
from NeuralNetwork.scenarios import (
    SPLITS, is_boss, load_bench_set, load_contested_extra, load_contested_set, scenario_battle,
)
from SearchEngine import my_mcts
from SearchEngine.models import PRIOR_EVEN, PUCT_C, ROOT_C, TREE_C

BENCH = load_bench_set()
SMALL = "Roark-012"  # one of mine against Dawn 1-P's one


def test_wilson_and_mean_ci():
    low, high = arena.wilson(50, 100)
    assert 0.40 < low < 0.41 and 0.59 < high < 0.60
    assert arena.wilson(0, 0) == (0.0, 0.0)
    assert arena.wilson(10, 10)[1] == 1.0
    mean, half = arena.mean_ci([1.0, 3.0])
    assert mean == 2.0 and math.isclose(half, 1.96 * math.sqrt(2 / 2))
    assert arena.mean_ci([5.0]) == (5.0, 0.0)


def _battle(value, win, dead, searched=2, iterations=200, stops=0):
    return {"value": value, "win": win, "dead": dead, "worth_lost": 100 * dead, "decisions": 3,
            "searched": searched, "iterations": iterations, "stops": stops, "search_s": 0.01 * searched,
            "wall_s": 0.1, "capped": 0}


def test_summarize_and_paired():
    battles = [_battle(1.0, 1, 0), _battle(0.5, 1, 2, stops=1), _battle(0.0, 0, 0)]
    s = arena.summarize(battles)
    assert s["n"] == 3 and math.isclose(s["win"], 2 / 3)
    assert s["deaths_per_win"] == 1.0  # deaths count only in wins
    assert math.isclose(s["value"], 0.5)
    assert s["it_per_decision"] == 100 and math.isclose(s["us_per_it"], 100.0)
    assert math.isclose(s["stop_share"], 1 / 6)
    results = {("a", "x"): _battle(1.0, 1, 0), ("a", "y"): _battle(0.5, 1, 0),
               ("b", "x"): _battle(0.0, 0, 0), ("b", "y"): _battle(0.0, 0, 0)}
    mean, _ = arena.paired(results, ["a", "b"], "x", "y")
    assert mean == 0.25


def test_worth_lost_counts_in_wins_only():
    battles = [dict(_battle(0.5, 1, 1), worth_lost=40), dict(_battle(0.2, 1, 2), worth_lost=300),
               dict(_battle(0.0, 0, 3), worth_lost=500)]
    assert arena.summarize(battles)["worth_lost_per_win"] == 170.0


def test_a_battle_says_who_died_and_their_worth():
    scn = BENCH["roark"][SMALL]
    b = arena.play_all({SMALL: scn}, [arena.Agent("tiny", 0.001)], workers=0)[(SMALL, "tiny")]
    assert bin(b["dead_mask"]).count("1") == b["dead"] and b["dead_mask"] < 1 << len(scn["my_team"])
    assert b["worth_lost"] == sum(p["worth"] for i, p in enumerate(scn["my_team"]) if b["dead_mask"] >> i & 1)


def test_a_battle_plays_to_the_end_in_this_process():
    scn = BENCH["roark"][SMALL]
    out = arena.play_all({SMALL: scn}, [arena.Agent("tiny", 0.001), arena.Agent("tiny c", 0.001, c=0.5)],
                         workers=0)
    for agent in ("tiny", "tiny c"):
        b = out[(SMALL, agent)]
        assert 1 <= b["decisions"] < arena.MAX_DECISIONS and b["iterations"] >= b["searched"]
        assert b["win"] in (0, 1) and 0.0 <= b["value"] <= 1.0
    win, value = arena.rollout_estimate(scn, 1, n=2)
    assert 0.0 <= win <= 1.0 and 0.0 <= value <= 1.0


def test_a_network_agent_plays_and_needs_weights(tmp_path):
    """A network arm loads its weights once and plays to the end; without weights it's refused"""
    path = str(tmp_path / "net.npz")
    weights.save(path, weights.random_model(seed=3))
    scn = BENCH["roark"][SMALL]
    out = arena.play_all({SMALL: scn}, [arena.Agent("net", 0.001, "network", weights=path)], workers=0)
    b = out[(SMALL, "net")]
    assert 1 <= b["decisions"] < arena.MAX_DECISIONS and b["iterations"] >= b["searched"]
    assert b["win"] in (0, 1) and 0.0 <= b["value"] <= 1.0
    assert arena._apply(arena.Agent("net", 0.1, "network", weights=path)) is arena._net(path)  # pylint: disable=protected-access
    try:
        arena._apply(arena.Agent("net", 0.1, "network"))  # pylint: disable=protected-access
        assert False, "a network agent without weights was accepted"
    except ValueError:
        pass
    finally:
        arena._apply(arena.Agent("x", 0.1))  # pylint: disable=protected-access


def test_an_iteration_agent_runs_that_many_and_repeats():
    """A fixed count (NN_PLAN Step 8): every searched decision runs exactly that many iterations (the stop
    rule can't fire this early), and the same seed plays the same battle"""
    scn = BENCH["roark"][SMALL]
    agent = arena.Agent("it", 0.0, iterations=7)
    a = arena.play_all({SMALL: scn}, [agent], workers=0, first_seed=5)[(SMALL, "it")]
    b = arena.play_all({SMALL: scn}, [agent], workers=0, first_seed=5)[(SMALL, "it")]
    assert a["searched"] >= 1 and a["iterations"] == 7 * a["searched"]
    for key in ("value", "win", "dead", "decisions", "iterations", "longest_quiet"):
        assert a[key] == b[key], key
    assert 0 <= a["longest_quiet"] <= a["decisions"]


def test_play_all_takes_a_seed_per_scenario(monkeypatch):
    tasks = []
    monkeypatch.setattr(arena, "_map", lambda _fn, t, *_args: tasks.extend(t) or {})
    agents = [arena.Agent("a", 0.1), arena.Agent("b", 0.1)]
    arena.play_all({"x": {}, "y": {}}, agents, 1, 100)
    assert sorted((key, seed) for key, _, _, seed in tasks) == [
        (("x", "a"), 100), (("x", "b"), 100), (("y", "a"), 101), (("y", "b"), 101)]
    tasks.clear()
    arena.play_all({"y": {}}, agents, 1, 100, seeds={"y": 7})
    assert sorted(seed for *_, seed in tasks) == [7, 7]


def test_a_stall_is_quiet_run_decisions_that_left_the_foe_hp():
    battles = [dict(_battle(1.0, 1, 0), longest_quiet=arena.QUIET_RUN),
               dict(_battle(1.0, 1, 0), longest_quiet=arena.QUIET_RUN - 1), _battle(0.0, 0, 0)]
    assert [arena.stalled(b) for b in battles] == [True, False, False]
    assert math.isclose(arena.summarize(battles)["stalled"], 1 / 3)
    battle = scenario_battle(BENCH["roark"][SMALL])
    hp = sum(max(int(battle[(6 + s) * POK_LEN + _POK_CURRENT_HP]), 0) for s in range(6))
    assert hp > 0 and arena._foe_hp(battle) == hp  # pylint: disable=protected-access


def test_an_agent_sets_and_restores_c():
    def current():
        return my_mcts.TREE_C, my_mcts.ROOT_C, my_mcts.PUCT_C, my_mcts.PRIOR_EVEN

    default = (TREE_C, ROOT_C, PUCT_C, PRIOR_EVEN)
    assert current() == default  # the battle test put them back
    # pylint: disable=protected-access
    arena._apply(arena.Agent("x", 0.1, c=0.5, root_c=0.7, puct=0.9, even=0.25))
    assert current() == (0.5, 0.7, 0.9, 0.25)
    arena._apply(arena.Agent("x", 0.1))
    assert current() == default


def test_an_agent_with_a_policy_prior_needs_a_head(tmp_path):
    """even under 1 asks for a network with a policy head, and the setting doesn't outlive the refusal"""
    plain, headed = str(tmp_path / "plain.npz"), str(tmp_path / "headed.npz")
    weights.save(plain, weights.random_model(seed=1))
    weights.save(headed, weights.random_model(dict(weights.DEFAULT_WIDTHS, policy=8), seed=1))
    # pylint: disable=protected-access
    with pytest.raises(ValueError, match="no policy head"):
        arena._apply(arena.Agent("x", 0.1, "network", weights=plain, puct=1.0, even=0.25))
    net = arena._apply(arena.Agent("x", 0.1, "network", weights=headed, puct=1.0, even=0.25))
    assert net.policy is not None
    arena._apply(arena.Agent("x", 0.1))
    assert my_mcts.PRIOR_EVEN == PRIOR_EVEN


def test_bench_set_is_stored_and_builds():
    """The stored set, not a fresh draw: 300 Roark scenarios, 12 per split in the cost sample"""
    roark, cost = BENCH["roark"], BENCH["cost_sample"]
    assert len(roark) == 300 and all(s["split"] == "Roark" for s in roark.values())
    assert 0.3 < sum(is_boss(s["trainer"]) for s in roark.values()) / len(roark) < 0.5
    assert sum(s["trainer"] == "Gym Leader Roark 1" for s in roark.values()) >= 30
    assert [sum(s["split"] == split for s in cost.values()) for split in SPLITS] == [12] * len(SPLITS)
    for scn in (*roark.values(), *cost.values()):
        assert scenario_battle(scn).size == 12 * POK_LEN + FIELD_LEN


def test_contested_set_is_stored_contested_and_apart_from_the_bench_set():
    """300 scenarios per split, each with a stored 32-rollout estimate in (0, 0.5], none in the bench set"""
    data = load_contested_set()
    estimates = data["estimates"]
    parts = [data[split.lower()] for split in SPLITS]
    assert set(estimates) == {k for part in parts for k in part}
    bench = {json.dumps(v, sort_keys=True) for part in ("roark", "cost_sample") for v in BENCH[part].values()}
    for split, part in zip(SPLITS, parts):
        assert len(part) == 300 and all(s["split"] == split for s in part.values())
        assert all(arena.contested(estimates[k][0]) for k in part)
        assert not bench & {json.dumps(v, sort_keys=True) for v in part.values()}
        for scn in list(part.values())[:20]:
            assert scenario_battle(scn).size == 12 * POK_LEN + FIELD_LEN


def test_contested_extra_is_stored_contested_and_apart_from_both_sets():
    """1,200 scenarios per split, each with a stored 32-rollout estimate in (0, 0.5], none in the bench set
    or the contested set, none twice"""
    data, fixed = load_contested_extra(), load_contested_set()
    estimates = data["estimates"]
    parts = [data[split.lower()] for split in SPLITS]
    assert set(estimates) == {k for part in parts for k in part}
    taken = {json.dumps(v, sort_keys=True) for part in ("roark", "cost_sample") for v in BENCH[part].values()}
    taken |= {json.dumps(v, sort_keys=True) for split in SPLITS for v in fixed[split.lower()].values()}
    drawn = [json.dumps(v, sort_keys=True) for part in parts for v in part.values()]
    assert len(set(drawn)) == len(drawn) == 1200 * len(SPLITS) and not taken & set(drawn)
    for split, part in zip(SPLITS, parts):
        assert len(part) == 1200 and all(s["split"] == split for s in part.values())
        assert all(arena.contested(estimates[k][0]) for k in part)
        assert not set(part) & {k for s in SPLITS for k in fixed[s.lower()]}
        for scn in list(part.values())[:5]:
            assert scenario_battle(scn).size == 12 * POK_LEN + FIELD_LEN


def test_contested_is_above_0_and_at_most_half():
    assert [arena.contested(x) for x in (0.0, 1 / 32, 0.5, 17 / 32, 1.0)] == [False, True, True, False, False]


def test_nearly_decided_is_a_rollout_win_share_of_90_percent_or_more(monkeypatch):
    for share, decided in ((0.9, True), (1.0, True), (0.875, False), (0.0, False)):
        monkeypatch.setattr(arena, "rollout_estimate", lambda scn, seed, s=share: (s, s))
        assert arena.nearly_decided({}, 0) is decided
