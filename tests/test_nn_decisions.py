"""NeuralNetwork/decisions.py: the labels, the picks that take no search, the set's file, and a candidate and
an arm searched in this process. The compiled run is `python -m NeuralNetwork.make_decisions make --smoke`."""
import numpy as np
import pytest
from Models.constants import _FIELD_MY_POK
from Models.idx_const import MOVE_STRIDE, POK_LEN, Pok
from NeuralNetwork import arena, decisions, weights
from NeuralNetwork.inference import Net
from NeuralNetwork.scenarios import load_bench_set, scenario_battle
from SearchEngine import my_mcts
from SearchEngine.models import N_SLOTS, ROOT_C, TREE_C, ACTION_SLOT, GameState, valid_action_mask

BENCH = load_bench_set()["roark"]
C, R = len(decisions.REF_C), decisions.REF_RUNS


def _battle(min_team=3):
    """A start position with switches to pick from"""
    scn = next(s for s in BENCH.values() if len(s["my_team"]) >= min_team)
    return scenario_battle(scn)


def _refs(*values):
    """The same values for every reference search, NaN for the other slots"""
    row = np.full(N_SLOTS, np.nan)
    row[:len(values)] = values
    return np.tile(row, (C, R, 1))


@pytest.fixture(name="net_path")
def _net_path(tmp_path):
    path = str(tmp_path / "value.npz")
    weights.save(path, weights.random_model())
    return path


def test_labels():
    assert decisions.label_of(_refs(0.02, 0.03), (0,))[0] == "out"
    assert decisions.label_of(_refs(0.97, 0.5), (1,))[0] == "out"
    assert decisions.label_of(_refs(0.5, 0.49), (1,))[0] == "flat"
    assert decisions.label_of(_refs(0.5, 0.4, 0.45), (2, 0)) == ("hard", 0)  # one tempting pick is enough
    assert decisions.label_of(_refs(0.5, 0.4, 0.49), (2, 0)) == ("obvious", 0)
    assert decisions.label_of(_refs(0.4, 0.5), (1, -1)) == ("obvious", 1)  # no attack to pick
    # One c's searches say the pick loses, the other's say it doesn't
    refs = _refs(0.5, 0.4, 0.45)
    refs[1, :, 2] = 0.5
    assert decisions.label_of(refs, (2,))[0] == "unclear"


def test_equal_attacks_cost_nothing():
    """Two attacks with the same value: picking either is right, so it isn't a hard position"""
    refs = _refs(0.6, 0.6, 0.3)
    assert decisions.label_of(refs, (0,))[0] == decisions.label_of(refs, (1,))[0] == "obvious"
    loss, mistake = decisions.losses(decisions.reference_values(refs)[None], np.array([[0], [1]]))
    assert loss[0] == 0.0 and mistake[0] == 0.0


def test_reference_values_skip_unvisited():
    refs = _refs(0.5, 0.4)
    refs[0, 0, 1] = np.nan
    values = decisions.reference_values(refs)
    assert values[0] == 0.5 and np.isclose(values[1], 0.4) and np.isneginf(values[2:]).all()


def test_kinds_and_hardest_attack():
    battle = _battle()
    mask = int(valid_action_mask(battle))
    kinds = decisions.action_kinds(battle[None])[0]
    assert [decisions.KINDS[k] for k in kinds[4:]] == ["attack"] + ["switch"] * 6
    hardest = int(decisions.hardest_attacks(battle[None], [mask])[0])
    assert mask >> hardest & 1 and decisions.KINDS[kinds[hardest]] == "attack"
    # Only the valid moves count: without them there's no attack to pick
    assert decisions.hardest_attacks(battle[None], [mask & ~0b1111])[0] == -1
    # The kinds follow the move, not the slot
    base = battle[_FIELD_MY_POK] * POK_LEN
    first = base + Pok.MOVE1_ID
    moves = [battle[first + i * MOVE_STRIDE:first + (i + 1) * MOVE_STRIDE].copy() for i in range(2)]
    for i in range(2):
        battle[first + i * MOVE_STRIDE:first + (i + 1) * MOVE_STRIDE] = moves[1 - i]
    swapped = decisions.action_kinds(battle[None])[0]
    assert swapped[0] == kinds[1] and swapped[1] == kinds[0]


def test_one_move_look_covers_the_valid_actions(net_path):
    state = GameState(_battle())
    mask = int(valid_action_mask(state.battle_array))
    before = state.battle_array.copy()
    look = decisions.one_move_look(state, mask, Net.load(net_path), samples=1)
    assert (np.isfinite(look) == decisions.valid_slots([mask])[0]).all()
    assert (state.battle_array == before).all()


def test_parse_arm():
    def path(model):
        return f"{model}.npz"
    today = decisions.parse_arm("today", path, 2500)
    assert (today.c, today.root_c, today.iterations, today.weights) == (None, None, 2500, "None.npz")
    arm = decisions.parse_arm("c=0.1,root_c=0.5,iterations=400,model=who_all", path, 2500)
    assert (arm.c, arm.root_c, arm.iterations, arm.weights) == (0.1, 0.5, 400, "who_all.npz")
    assert arm.puct is None and decisions.parse_arm("puct=0.3", path, 2500).puct == 0.3
    assert arm.even is None and decisions.parse_arm("puct=1,even=0.25", path, 2500).even == 0.25
    for bad in ("prior=1", "c=", "c"):
        with pytest.raises(ValueError):
            decisions.parse_arm(bad, path, 2500)


def _row(i, label="hard", kind=0):
    battle = _battle()
    return {"id": i, "state": battle, "mask": int(valid_action_mask(battle)), "split": 0, "seed": 10 + i,
            "run": "loop_gen1", "label": label, "kind": kind, "refs": _refs(0.5, 0.4), "look": 1,
            "hardest": 0}


def test_set_round_trips_and_refuses_another_layout(tmp_path, monkeypatch):
    path = str(tmp_path / "decisions" / "s.npz")
    rows = [_row(0), _row(1, kind=2), _row(2, "obvious")]
    counts = {"hard attack": 30, "hard switch": 10, "obvious": 60, "out": 100}
    decisions.save_set(path, rows, counts, {"runs": ["loop_gen1"]})
    data = decisions.load_set(path)
    assert (data["states"] == np.array([r["state"] for r in rows])).all()
    assert list(data["kind"]) == [0, 2, 0] and list(data["hard"]) == [True, True, False]
    assert data["meta"]["counts"] == counts and np.isnan(data["refs"][0, 0, 0, 2])
    # The natural mix: 30, 10 and 60 of the 100 candidates that are hard or obvious
    assert np.allclose(decisions.natural_weights(data), [0.3, 0.1, 0.6])
    assert "200 candidates examined" in decisions.summary(data)
    monkeypatch.setattr(decisions, "layout_hash", lambda: "another")
    with pytest.raises(decisions.SetMismatch):
        decisions.load_set(path)


def test_report_pairs_the_arms(tmp_path, monkeypatch):
    path = str(tmp_path / "s.npz")
    decisions.save_set(path, [_row(0), _row(1), _row(2, "obvious")], {"hard attack": 1, "obvious": 1}, {})
    data = decisions.load_set(path)
    picks = {"today": np.array([[1, 1, 0], [1, 0, 0]]), "c=0.1": np.zeros((2, 3), dtype=int)}
    values = decisions.set_values(data)
    loss, mistake = decisions.losses(values, picks["today"])
    assert np.allclose(loss, [0.1, 0.05, 0.0]) and np.allclose(mistake, [1.0, 0.5, 0.0])
    monkeypatch.setattr(decisions, "BIG", 0.05)
    text = decisions.report(data, picks, "a title")
    assert "| c=0.1 | 0.0000 ± 0.0000, 0%" in text and "Value saved against today" in text
    assert "+0.0750" in text  # today's mean loss on the two hard ones
    # Against each reference: today's picks on the two hard ones lose 0.1 three times out of four
    by_ref = text.partition("Hard positions by reference")[2]
    rows = {line.split(" | ")[0]: line for line in by_ref.splitlines()}
    assert "| 50% |" in rows["| today"] and rows["| today"].count("75.0%, 75.0%") == 3
    assert "| 100% |" in rows["| c=0.1"] and rows["| c=0.1"].count("0.0%, 0.0%") == 3
    base = decisions.baselines(data, values)
    assert np.allclose(base["random"][0], 0.05) and np.allclose(base["one-move look"][0], 0.1)
    assert np.allclose(base["hardest attack"][0], 0.0)


def test_collect_keeps_the_quotas(monkeypatch):
    monkeypatch.setattr(decisions, "HARD_PER_KIND", 1)
    monkeypatch.setattr(decisions, "OBVIOUS", 1)
    found = [("hard", 0), ("hard", 0), ("obvious", 0), ("flat", None), ("hard", 2), ("obvious", 1),
             ("hard", 1), ("hard", 1)]
    monkeypatch.setattr(decisions, "examine", lambda task: {
        "id": task[0]["id"], "label": found[task[0]["id"]][0], "kind": found[task[0]["id"]][1]})
    kept, counts = decisions.collect([{"id": i} for i in range(len(found))], "w", 0, None)
    assert [r["id"] for r in kept] == [0, 2, 4, 6]
    # It stops when the set is full, so the last one isn't examined
    assert counts == {"hard attack": 2, "obvious": 2, "flat": 1, "hard switch": 1, "hard status": 1}


def test_examine_and_score_leave_the_search_as_it_was(net_path):
    """A real candidate through examine and an arm through score, a few iterations each, both repeat"""
    battle = _battle()
    mask = int(valid_action_mask(battle))
    cand = {"id": 3, "state": battle, "mask": mask, "split": 0, "seed": 5, "run": "x"}
    first, second = (decisions.examine((cand, net_path, 20)) for _ in range(2))
    assert first["label"] in decisions.LABELS and first["label"] == second["label"]
    if "refs" in first:
        assert np.array_equal(first["refs"], second["refs"], equal_nan=True)
        assert first["refs"].shape == (C, R, N_SLOTS)
    agent = arena.Agent("c=0.05", 0.0, "network", c=0.05, weights=net_path, iterations=15)
    key, slot = decisions.score_task((("a", 0, 0), battle, agent, 1))
    assert key == ("a", 0, 0) and slot in ACTION_SLOT.values() and mask >> slot & 1
    assert (my_mcts.TREE_C, my_mcts.ROOT_C) == (TREE_C, ROOT_C)
