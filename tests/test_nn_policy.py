"""The policy head (NN_PLAN Step 10c): its inputs are the damage estimates it says, the njit head is the torch
one, priors cover the valid actions only, the value doesn't change, a weights file without a head keeps
loading, and the data and training run on small sets. The torch parts are skipped without torch
(requirements-train.txt)."""
import importlib
import json
import numpy as np
import pytest
from Models.constants import _FIELD_MY_POK, _FIELD_OPP_POK, _POK_CURRENT_HP, _POK_ID
from Models.idx_const import MOVE_STRIDE, OFFSET_MOVE, POK_LEN
from NeuralNetwork import inference as I
from NeuralNetwork import models as M
from NeuralNetwork import policy_data
from NeuralNetwork import weights as W
from NeuralNetwork.scenarios import SPLITS, scenario, scenario_battle
from NeuralNetwork.trainset import encode_all
from SearchEngine.models import ACTION_ORDER, N_SLOTS, GameState, valid_action_mask
from battle_driver import SCENARIOS, build_scenario, play_battle

TOL = 1e-4
WIDTHS = dict(W.DEFAULT_WIDTHS, policy=24)


def _states():
    """Start states of one scenario per split plus states of played battles, some with Pokemon fainted, none
    over"""
    states = [scenario_battle(scenario(1, split)) for split in SPLITS]
    played = []
    for seed, name in enumerate(list(SCENARIOS)[:3]):
        play_battle(build_scenario(name), seed, on_turn=lambda arr, _a: played.append(arr.copy()))
    return [s for s in states + played[::3] if valid_action_mask(s)]


@pytest.fixture(name="states", scope="module")
def fixture_states():
    """States shared by the module, played once"""
    return _states()


@pytest.fixture(name="model", scope="module")
def fixture_model():
    """Random weights with a policy head of a width the default doesn't have"""
    return W.random_model(WIDTHS, seed=7)


@pytest.fixture(name="net", scope="module")
def fixture_net(model):
    """The model's Net"""
    return I.Net(*I.pack(model), policy=I.pack_policy(model))


def _policy(net, arr):
    """(mask, priors, (value, win, dead)) of a state"""
    mask = int(valid_action_mask(arr))
    priors = np.zeros(I.N_ACTIONS)
    return mask, priors, net.leaf_policy(arr, mask, priors)


def _encoded(arr):
    feats, ids, slot_map = M.new_buffers()
    M.encode(arr, feats, ids, slot_map)
    return feats, ids, slot_map


def test_the_actions_are_the_search_s():
    """Slots 0-3 moves, 4 Struggle, 5-10 switches to party slots 0-5"""
    assert I.N_ACTIONS == N_SLOTS == len(ACTION_ORDER)
    assert ACTION_ORDER[4][1] == 10
    assert [a[1] for a in ACTION_ORDER[5:]] == list(range(6))


def test_inputs_are_the_foe_s_damage_estimates(states):
    """Every live slot's numbers are _estimate_move's, the foe's moves into it and the encoder's matchup"""
    for arr in states:
        feats, _, slot_map = _encoded(arr)
        out = np.full((6, M.POLICY_FEATS), 9.0, dtype=np.float32)
        M.policy_feats(arr, feats, slot_map, out)
        foe = arr[(arr[_FIELD_OPP_POK] + 6) * POK_LEN:][:POK_LEN]
        names = list(M.POLICY_NAMES)
        for s in range(6):
            p = slot_map[s]
            alive = p >= 0 and arr[p * POK_LEN + _POK_CURRENT_HP] > 0 and foe[_POK_CURRENT_HP] > 0
            if not alive:
                assert (out[s] == 0).all()
                continue
            me = arr[p * POK_LEN:(p + 1) * POK_LEN]
            weather = M.effective_weather(arr)
            damage = []
            for m in range(4):
                mv = foe[OFFSET_MOVE + m * MOVE_STRIDE:OFFSET_MOVE + (m + 1) * MOVE_STRIDE]
                if mv[0] != 0:
                    damage.append(M._estimate_move(
                        foe, me, mv, weather, arr[M._FIELD_GRAVITY_TURNS] > 0, arr[M._FIELD_OPP_SIDE_COND],
                        arr[M._FIELD_MY_SIDE_COND], arr[6 * POK_LEN:12 * POK_LEN])[3])
            share = sorted(min(1.5, d / me[_POK_CURRENT_HP]) for d in damage)
            assert np.isclose(out[s, names.index("best_in")], share[-1], atol=TOL)
            second = share[-2] if len(share) > 1 else 0.0
            assert np.isclose(out[s, names.index("second_in")], second, atol=TOL)
            assert out[s, names.index("ko_in")] == (max(damage) >= me[_POK_CURRENT_HP])
            assert np.isclose(out[s, names.index("mean_in")], np.mean(share), atol=TOL)
            assert np.isclose(out[s, names.index("hp")], me[_POK_CURRENT_HP] / me[M._POK_MAX_HP], atol=TOL)
            assert out[s, names.index("faster")] == (me[M._POK_SPEED] > foe[M._POK_SPEED])
            at = M.MOVES_OFFSET + np.arange(4) * M.MOVE_LEN + s * 4 * M.MOVE_LEN + M.MOVE_STATIC_LEN
            mine = feats[at + M.MOVE_DYN_NAMES.index("damage")]
            assert np.isclose(out[s, names.index("best_out")], mine.max(), atol=TOL)
            assert np.isclose(out[s, names.index("mean_out")], mine.sum() / 4, atol=TOL)
            assert out[s, names.index("ko_out")] == feats[at + M.MOVE_DYN_NAMES.index("ko")].max()
        if foe[_POK_CURRENT_HP] > 0:
            assert out[0].any() or arr[slot_map[0] * POK_LEN + _POK_CURRENT_HP] <= 0


def test_inputs_are_zero_against_a_fainted_foe(states):
    arr = states[0].copy()
    arr[(arr[_FIELD_OPP_POK] + 6) * POK_LEN + _POK_CURRENT_HP] = 0
    feats, _, slot_map = _encoded(arr)
    out = np.ones((6, M.POLICY_FEATS), dtype=np.float32)
    M.policy_feats(arr, feats, slot_map, out)
    assert (out == 0).all()


def test_priors_cover_the_valid_actions(states, net):
    """They sum to 1 over the valid actions, 0 elsewhere, and reading the state writes nothing"""
    for arr in states:
        before = arr.copy()
        mask, priors, _ = _policy(net, arr)
        assert mask
        assert (arr == before).all()
        assert np.isclose(priors.sum(), 1.0)
        for a in range(I.N_ACTIONS):
            assert (priors[a] > 0) == bool(mask >> a & 1)


def test_a_battle_that_is_over_has_no_priors(states, net):
    arr = states[0].copy()
    arr[(arr[_FIELD_OPP_POK] + 6) * POK_LEN + _POK_CURRENT_HP] = 0
    priors = np.full(I.N_ACTIONS, 9.0)
    net.leaf_policy(arr, 0, priors)
    assert (priors == 0).all()


def test_the_head_doesn_t_change_the_value(states, model, net):
    """The same model without the head gives the same leaf, bit for bit"""
    plain_params = {k: v for k, v in model.params.items() if not k.startswith(("pmove", "pswitch"))}
    meta = {k: v for k, v in model.meta.items() if k != "policy_hash"}
    meta["widths"] = {k: v for k, v in model.meta["widths"].items() if k != "policy"}
    plain = I.Net(*I.pack(W.Model(plain_params, model.vocab, meta)))
    assert plain.policy is None
    for arr in states:
        assert plain.leaf_value(arr) == net.leaf_value(arr) == _policy(net, arr)[2]


def test_priors_follow_the_party_order(states, net):
    """The party order decides which slot a Pokemon's switch has, not its prior"""
    for arr in states:
        mine = [i for i in range(6) if arr[i * POK_LEN + _POK_ID] != 0]
        bench = [i for i in mine if i != arr[_FIELD_MY_POK]]
        if len(bench) < 2:
            continue
        mask, priors, _ = _policy(net, arr)
        a, b = bench[0], bench[-1]
        swapped = arr.copy()
        swapped[a * POK_LEN:(a + 1) * POK_LEN] = arr[b * POK_LEN:(b + 1) * POK_LEN]
        swapped[b * POK_LEN:(b + 1) * POK_LEN] = arr[a * POK_LEN:(a + 1) * POK_LEN]
        mask2, priors2, _ = _policy(net, swapped)
        order = list(range(6))
        order[a], order[b] = order[b], order[a]
        assert [mask2 >> (5 + i) & 1 for i in range(6)] == [mask >> (5 + order[i]) & 1 for i in range(6)]
        for i in range(6):
            assert np.isclose(priors2[5 + i], priors[5 + order[i]], atol=1e-5)
        assert np.allclose(priors2[:5], priors[:5], atol=1e-5)


# ─── weights file ───────────────────────────────────────────────────────────────

def test_a_file_without_a_head_loads_as_before(tmp_path):
    path = tmp_path / "net.npz"
    W.save(path, W.random_model(seed=3))
    assert I.Net.load(path).policy is None
    assert I.pack_policy(W.load(path)) is None


def test_round_trip(tmp_path, model, net):
    path = tmp_path / "net.npz"
    W.save(path, model)
    loaded = I.Net.load(path)
    assert loaded.policy[1] == 24
    assert np.array_equal(loaded.policy[0], net.policy[0])
    assert np.array_equal(loaded.w, net.w)


def test_a_head_of_other_inputs_is_refused(tmp_path, model):
    changed = W.Model(dict(model.params), dict(model.vocab), dict(model.meta) | {"policy_hash": "other"})
    path = tmp_path / "net.npz"
    W.save(path, changed)
    with pytest.raises(W.WeightsMismatch):
        W.load(path)


def test_a_missing_or_wrong_head_is_refused(tmp_path, model):
    for change in (lambda p: p.pop("pswitch2.W"), lambda p: p.update({"pmove1.b": np.zeros(3, np.float32)})):
        params = dict(model.params)
        change(params)
        path = tmp_path / "net.npz"
        W.save(path, W.Model(params, model.vocab, model.meta))
        with pytest.raises(W.WeightsMismatch):
            W.load(path)


# ─── data ───────────────────────────────────────────────────────────────────────

def _shard(q, visits, mask):
    return {"q": np.array(q, dtype=np.float32), "visits": np.array(visits), "mask": np.array(mask)}


def test_qualifying_needs_a_play_that_matters():
    """Values 0.05 to 0.95 with the best and worst action GAP apart, only over visited, valid actions"""
    q = np.zeros((6, N_SLOTS), dtype=np.float32)
    visits = np.zeros((6, N_SLOTS), dtype=np.int32)
    visits[:, :3] = 10
    q[0, :3] = (0.5, 0.4, 0.3)     # matters
    q[1, :3] = (0.5, 0.48, 0.49)   # too close
    q[2, :3] = (0.98, 0.5, 0.4)    # about won
    q[3, :3] = (0.03, 0.01, 0.0)   # about lost
    q[4, :3] = (0.5, 0.5, 0.5)
    q[4, 5] = 0.1                  # a spread of one action never visited
    q[5, :3] = (0.5, 0.4, 0.3)
    mask = [0b111] * 5 + [0b1]     # the last one has one valid action
    got = policy_data.qualifying(_shard(q, visits, mask))
    assert got.tolist() == [True, False, False, False, False, False]
    empty = policy_data.qualifying(_shard(np.zeros((0, N_SLOTS)), np.zeros((0, N_SLOTS)), []))
    assert empty.shape == (0,)


def test_parts_resume_and_refuse_another_layout(tmp_path, monkeypatch):
    """load_parts joins the parts, stops at another battle layout, and counts what a restart can skip"""
    monkeypatch.setattr(policy_data, "DATA_DIR", str(tmp_path))
    folder = policy_data.data_dir("small")
    (tmp_path / "small").mkdir()
    states = np.array(_states()[:4], dtype=np.int32)
    batch = [{"i": i, "state": s, "mask": int(valid_action_mask(s)), "split": 0, "seed": i, "decision": 0,
              "q1k": np.zeros(N_SLOTS)} for i, s in enumerate(states)]
    found = {i: (np.ones(N_SLOTS, dtype=np.int32), np.full(N_SLOTS, 0.5)) for i in range(4)}
    meta = {"layout_hash": M.layout_hash()}
    policy_data.save_part(folder, 0, batch[:2], {i: found[i] for i in range(2)}, meta)
    policy_data.save_part(folder, 1, batch[2:], {i: found[i] for i in range(2, 4)}, meta)
    assert policy_data.done_parts(folder) == 2
    rows = policy_data.load_parts("small")
    assert rows["states"].shape == states.shape and rows["seed"].tolist() == [0, 1, 2, 3]
    values = policy_data.action_values(rows)
    for r, mask in zip(values, rows["mask"]):
        assert [np.isfinite(x) for x in r] == [bool(mask >> a & 1) for a in range(N_SLOTS)]
    policy_data.save_part(folder, 2, batch[:1], {0: found[0]}, {"layout_hash": "other"})
    with pytest.raises(policy_data.DataMismatch):
        policy_data.load_parts("small")


def test_a_searched_row_gives_the_teacher_s_values(tmp_path):
    """search_row searches a state with a network and returns visits and q per action slot"""
    path = tmp_path / "value.npz"
    W.save(path, W.random_model(seed=3))
    state = scenario_battle(scenario(3, SPLITS[2]))
    i, visits, q = policy_data.search_row((5, state, str(path), 60))
    mask = int(valid_action_mask(GameState(state).battle_array))
    assert i == 5 and visits.sum() == 60
    assert all(visits[a] == 0 for a in range(N_SLOTS) if not mask >> a & 1)
    assert np.isfinite(q).all()


# ─── torch ──────────────────────────────────────────────────────────────────────

torch = pytest.importorskip("torch")
T = importlib.import_module("NeuralNetwork.train_policy")
V = importlib.import_module("NeuralNetwork.train")


@pytest.fixture(name="trained_net", scope="module")
def fixture_trained_net():
    """A value model made by a ValueNet, and a PolicyHead with weights and biases that aren't zero"""
    torch.manual_seed(2)
    value = V.ValueNet()
    head = T.PolicyHead(value.widths | {"policy": 20})
    with torch.no_grad():
        for name, p in list(value.named_parameters()) + list(head.named_parameters()):
            if name.endswith("bias"):
                p.normal_(0.0, 0.1)
    return V.export(value.eval()), head.eval()


def test_torch_matches_njit(states, trained_net):
    """The packed head gives the torch head's logits, through a weights file's round trip of both"""
    model, head = trained_net
    with_policy = T.add_policy(model, head, {"note": "test"})
    net = I.Net(*I.pack(with_policy), policy=I.pack_policy(with_policy))
    inputs = T.features(T.value_net(model), np.array(states), "cpu")
    with torch.no_grad():
        logits = T.logits_of(head, inputs, torch.arange(len(states))).double().numpy()
    for arr, want in zip(states, logits):
        mask, priors, _ = _policy(net, arr)
        got = net.policy_buffers[2]
        for a in range(I.N_ACTIONS):
            if mask >> a & 1:
                # float16 features and float32 njit, so a looser bound than the value's
                assert abs(got[a] - want[a]) < 2e-2, (a, got[a], want[a])
        assert np.isclose(priors.sum(), 1.0)


def test_body_is_the_network_s_own_layers(states, trained_net):
    """The inputs read off the ValueNet's layers are the ones the njit forward leaves in scratch. It leaves a
    slot that isn't live as the last state had it, so those are 0 here and not compared"""
    model, _ = trained_net
    feats, ids, _, _ = encode_all(np.array(states))
    with torch.no_grad():
        enc, pok, hidden = T.body(T.value_net(model), torch.from_numpy(feats),
                                  torch.from_numpy(ids.astype(np.int64)))
    w, dims = I.pack(model)
    m, p, h = (int(x) for x in dims[:3])
    f, i, sm, scratch, probs = I.new_buffers(dims)
    for r, arr in enumerate(states):
        I.evaluate(arr, w, dims, f, i, sm, scratch, probs)
        emb = scratch[12 * m:12 * m + 12 * p].reshape(12, p)
        at = 12 * m + 12 * p + m + 4 * p + M.FIELD_FEATS + h
        live = np.array([f[M.POKS_OFFSET + s * M.POK_LEN_NN + I.ALIVE] > 0.5 for s in range(12)])
        assert np.abs(pok[r].numpy()[live] - emb[live]).max() < TOL
        assert (pok[r].numpy()[~live] == 0).all()
        assert np.abs(hidden[r].numpy() - scratch[at:at + h]).max() < TOL
        moves_dead = np.array([i[M.MOVE_IDS_OFFSET + k] == 0 for k in range(4)])
        assert (enc[r].numpy()[moves_dead] == 0).all()


def _rows(states):
    """Data rows over states: random values on the valid actions, some seeds held out"""
    rng = np.random.default_rng(3)
    rows = {"states": np.array(states, dtype=np.int32), "seed": np.arange(len(states), dtype=np.int64),
            "split": np.zeros(len(states), dtype=np.int8),
            "mask": np.array([int(valid_action_mask(s)) for s in states], dtype=np.int32)}
    rows["q"] = rng.random((len(states), N_SLOTS)).astype(np.float32)
    rows["q1k"] = rows["q"].copy()
    rows["visits"] = np.ones((len(states), N_SLOTS), dtype=np.int32)
    return rows


def test_training_runs_and_its_model_loads(states, trained_net, tmp_path):
    """A few epochs run, the held-out rows are scored, and the model with the head saves, loads and keeps its
    value"""
    model, _ = trained_net
    rows = _rows(states * 12)
    head, history, base = T.train(model, rows, policy_width=16, epochs=2, batch=32, log=lambda s: None)
    assert len(history) == 2 and set(history[0]["by_kind"]) == {"attack", "status", "switch"}
    assert set(base) == {"random", "stored q"}
    with_policy = T.add_policy(model, head, {"data": "test"})
    path = tmp_path / "value.npz"
    W.save(path, with_policy)
    net = I.Net.load(path)
    assert net.policy[1] == 16
    assert json.loads(json.dumps(W.load(path).meta["train"]["policy"]))["data"] == "test"
    before = I.Net(*I.pack(model))
    for arr in states[:3]:
        assert net.leaf_value(arr) == before.leaf_value(arr)


def test_the_target_puts_its_weight_on_the_better_actions():
    values = torch.tensor([[0.5, 0.4, 0.1, 0.9]])
    valid = torch.tensor([[True, True, True, False]])
    want = T.target(torch.where(valid, values, torch.zeros_like(values)), valid)
    assert want[0, 3] == 0.0 and torch.isclose(want.sum(), torch.tensor(1.0))
    assert want[0, 0] > want[0, 1] > want[0, 2]
    logits = torch.tensor([[2.0, 1.0, -4.0, 9.0]])
    expected = -(want[0, :3] * torch.log_softmax(logits[0, :3], -1)).sum()
    assert torch.isclose(T.loss_of(logits, want, valid), expected)


def test_score_weighs_by_the_best_action_s_kind():
    values = np.array([[0.5, 0.25, -np.inf], [0.2, 0.6, 0.59]])
    kinds = np.array([[0, 1, 2], [2, 1, 2]])
    got = T.score(np.array([1, 2]), values, kinds)
    assert np.isclose(got["lost"], (0.25 + 0.01) / 2)
    assert got["mistakes"] == 0.5 and got["big"] == 0.5
    assert np.isclose(got["by_kind"]["attack"], 0.25) and np.isclose(got["by_kind"]["status"], 0.01)
