"""NeuralNetwork/models.py: the state encoder covers the layout, keeps its widths, reads the array only
and draws no RNG"""
import random
import numpy as np
import pytest
from Models import idx_const
from Models.helper import VolStatus, VolStatus2, SideCondition
from NeuralNetwork import models as M
from NeuralNetwork import coverage
from NeuralNetwork.scenarios import scenario, scenario_battle, SPLITS
from battle_driver import SCENARIOS, build_scenario, play_battle

ENUMS = {
    "Pok": idx_const.Pok, "Move": idx_const.Move, "Flags": idx_const.Flags, "Sec": idx_const.Sec,
    "Item": idx_const.Item, "Field": idx_const.Field,
}
BITMAPS = {"VolStatus": VolStatus, "VolStatus2": VolStatus2, "SideCondition": SideCondition}
TURNS_PER_BATTLE = 40


def _names(cls):
    return {k for k, v in vars(cls).items() if k.isupper() and isinstance(v, int)}


def _states():
    """Start and mid-battle states from the engine scenarios and a sampled battle per split"""
    states = []

    def grab(arr, _action):
        states.append(arr.copy())

    for name in SCENARIOS:
        arr = build_scenario(name)
        states.append(arr.copy())
        play_battle(arr, 0, on_turn=grab, max_turns=TURNS_PER_BATTLE)
    for split in SPLITS:
        arr = scenario_battle(scenario(1, split))
        states.append(arr.copy())
        play_battle(arr, 1, on_turn=grab, max_turns=TURNS_PER_BATTLE)
    return states


@pytest.fixture(name="states", scope="module")
def fixture_states():
    """States shared by the module, played once"""
    return _states()


@pytest.mark.parametrize("cls_name", sorted(ENUMS))
def test_coverage_lists_every_slot(cls_name):
    """Every layout name is listed as encoded or ignored, and the table lists nothing extra"""
    table = coverage.TABLES[cls_name]
    names = _names(ENUMS[cls_name])
    assert not names - set(table), f"{cls_name} names missing from coverage.py: {sorted(names - set(table))}"
    assert not set(table) - names, f"coverage.py lists names {cls_name} doesn't have: {sorted(set(table) - names)}"
    bad = [k for k, v in table.items() if v != coverage.ENCODED and not v.startswith("ignored: ")]
    assert not bad, f"entries that are neither encoded nor ignored with a reason: {bad}"


@pytest.mark.parametrize("cls_name", sorted(BITMAPS))
def test_coverage_lists_every_bit(cls_name):
    """The encoder writes every bit of a bitmap, so each must be listed and encoded"""
    table = coverage.BIT_TABLES[cls_name]
    names = _names(BITMAPS[cls_name])
    assert set(table) == names, f"{cls_name}: missing {sorted(names - set(table))}, extra {sorted(set(table) - names)}"
    assert all(v == coverage.ENCODED for v in table.values())


def test_bit_features_follow_the_enums():
    assert [n for n, _ in M.VOL_BITS] == list(coverage.VOL_STATUS)
    assert [n for n, _ in M.VOL2_BITS] == list(coverage.VOL_STATUS2)
    assert [n for n, _ in M.SIDE_BITS] == list(coverage.SIDE_CONDITION)


def test_names_are_unique():
    for names in (M.MOVE_STATIC_NAMES + M.MOVE_DYN_NAMES, M.POK_NAMES, M.FIELD_NAMES):
        assert len(set(names)) == len(names)


def test_widths_add_up():
    """Each writer ends exactly where its name tuple says"""
    arr = scenario_battle(scenario(0, SPLITS[-1]))
    out = np.zeros(M.FEATS_LEN, dtype=np.float32)
    pok = arr[0:idx_const.POK_LEN]
    foe = arr[6 * idx_const.POK_LEN:7 * idx_const.POK_LEN]
    move_id = pok[idx_const.OFFSET_MOVE + idx_const.Move.ID]
    assert M.write_move_static(out, 0, move_id) == M.MOVE_STATIC_LEN
    assert M._write_move_dyn(out, 0, pok, 0, foe, 0, False, 0, 0, arr[:6 * idx_const.POK_LEN]) == M.MOVE_DYN_LEN
    assert M._write_pokemon(out, 0, pok) == M.POK_LEN_NN
    assert M._write_field(out, 0, arr, pok, foe, 0) == M.FIELD_FEATS
    assert M.FEATS_LEN == M.SLOTS * (4 * M.MOVE_LEN + M.POK_LEN_NN) + M.FIELD_FEATS


def test_encode_reads_only_and_draws_no_rng(states):
    feats, ids, slot_map = M.new_buffers()
    for arr in states:
        before = arr.copy()
        rng = random.getstate()
        np_rng = np.random.get_state()[1].copy()
        M.encode(arr, feats, ids, slot_map)
        assert (arr == before).all(), "encode wrote to the battle array"
        assert random.getstate() == rng, "encode drew from the RNG"
        assert (np.random.get_state()[1] == np_rng).all(), "encode drew from numpy's RNG"


def test_values_are_finite_and_bounded(states):
    feats, ids, slot_map = M.new_buffers()
    lo = np.full(M.FEATS_LEN, np.inf, dtype=np.float32)
    hi = np.full(M.FEATS_LEN, -np.inf, dtype=np.float32)
    for arr in states:
        M.encode(arr, feats, ids, slot_map)
        assert np.isfinite(feats).all()
        assert (ids >= 0).all()
        lo = np.minimum(lo, feats)
        hi = np.maximum(hi, feats)
    assert lo.min() >= -1.0 and hi.max() <= M._POWER_CAP, (lo.min(), hi.max())


def test_slot_order_and_fainted_slots(states):
    feats, ids, slot_map = M.new_buffers()
    for arr in states:
        M.encode(arr, feats, ids, slot_map)
        assert slot_map[0] == arr[idx_const.Field.MY_POK]
        assert slot_map[6] == arr[idx_const.Field.OPP_POK] + 6
        for side in range(2):
            bench = [p for p in slot_map[side * 6 + 1:side * 6 + 6] if p >= 0]
            assert bench == sorted(bench)
        for s in range(M.SLOTS):
            p = slot_map[s]
            dead = p < 0 or arr[p * idx_const.POK_LEN + idx_const.Pok.CURRENT_HP] <= 0
            block = feats[M.POKS_OFFSET + s * M.POK_LEN_NN:M.POKS_OFFSET + (s + 1) * M.POK_LEN_NN]
            moves = feats[M.MOVES_OFFSET + s * 4 * M.MOVE_LEN:M.MOVES_OFFSET + (s + 1) * 4 * M.MOVE_LEN]
            if dead:
                assert not block.any() and not moves.any(), f"slot {s} is fainted or empty but encoded"
                assert not ids[s * M.N_POK_IDS:(s + 1) * M.N_POK_IDS].any()
            else:
                assert block[M.POK_NAMES.index("alive")] == 1.0


def test_static_move_part_depends_on_the_id_only(states):
    """Same move id, same static block, whoever knows it"""
    feats, ids, slot_map = M.new_buffers()
    seen = {}
    for arr in states:
        M.encode(arr, feats, ids, slot_map)
        for k in range(M.SLOTS * 4):
            move_id = ids[M.MOVE_IDS_OFFSET + k]
            if move_id == 0:
                continue
            static = feats[M.MOVES_OFFSET + k * M.MOVE_LEN:M.MOVES_OFFSET + k * M.MOVE_LEN + M.MOVE_STATIC_LEN]
            if move_id in seen:
                assert (seen[move_id] == static).all(), f"move {move_id}'s static block changed"
            else:
                seen[move_id] = static.copy()


def test_bench_order_follows_party_slots():
    """Swapping two of my bench Pokemon swaps their encoded blocks and nothing else"""
    arr = scenario_battle(scenario(3, "Champion", size=6))
    a, b = [i for i in range(6) if i != arr[idx_const.Field.MY_POK]][:2]
    swapped = arr.copy()
    n = idx_const.POK_LEN
    swapped[a * n:(a + 1) * n], swapped[b * n:(b + 1) * n] = arr[b * n:(b + 1) * n], arr[a * n:(a + 1) * n].copy()
    f1, f2 = M.to_nn_input(arr), M.to_nn_input(swapped)

    def blocks(f):
        poks = f[M.POKS_OFFSET:M.FIELD_OFFSET].reshape(M.SLOTS, M.POK_LEN_NN)
        moves = f[M.MOVES_OFFSET:M.POKS_OFFSET].reshape(M.SLOTS, 4 * M.MOVE_LEN)
        return poks, moves

    p1, m1 = blocks(f1)
    p2, m2 = blocks(f2)
    sa, sb = 1 + a - (a > arr[idx_const.Field.MY_POK]), 1 + b - (b > arr[idx_const.Field.MY_POK])
    order = list(range(M.SLOTS))
    order[sa], order[sb] = sb, sa
    assert (p1[order] == p2).all() and (m1[order] == m2).all()
    assert (f1[M.FIELD_OFFSET:] == f2[M.FIELD_OFFSET:]).all()


def test_matchup_sees_a_ko():
    """A full-HP foe isn't KO'd, the same foe at 1 HP is, by every damaging move that hits it"""
    arr = scenario_battle(scenario(0, "Roark"))
    feats = M.to_nn_input(arr)
    ko = M.MOVE_STATIC_LEN + M.MOVE_DYN_NAMES.index("ko")
    dmg = M.MOVE_STATIC_LEN + M.MOVE_DYN_NAMES.index("damage")
    foe = (arr[idx_const.Field.OPP_POK] + 6) * idx_const.POK_LEN
    arr[foe + idx_const.Pok.CURRENT_HP] = 1
    low = M.to_nn_input(arr)
    for m in range(4):
        base = M.MOVES_OFFSET + m * M.MOVE_LEN
        if low[base + dmg] > 0:
            assert low[base + ko] == 1.0
        assert feats[base + ko] == 0.0 or feats[base + dmg] == 1.0


# ── Matchup estimates for the moves the plain damage calc gets wrong ─────────

def _estimate(make_pokemon, att_args, dfn_args, slot=0, party=None):
    """_estimate_move's expected damage for att's move slot into dfn, both as plain arrays"""
    att = make_pokemon(*att_args[:4], **(att_args[4] if len(att_args) > 4 else {})).to_np()
    dfn = make_pokemon(*dfn_args[:4], **(dfn_args[4] if len(dfn_args) > 4 else {})).to_np()
    if party is None:
        party = np.zeros(6 * idx_const.POK_LEN, dtype=np.int32)
        party[:idx_const.POK_LEN] = att
    mv = att[idx_const.OFFSET_MOVE + slot * idx_const.MOVE_STRIDE:idx_const.OFFSET_MOVE + (slot + 1) * idx_const.MOVE_STRIDE]
    return M._estimate_move(att, dfn, mv, 0, False, 0, 0, party)[3], att, dfn, mv


def _hit(att, dfn, mv, power=None, first=False):
    return M._one_hit(att, dfn, mv, 0, False, 0, 0, mv[idx_const.Move.POWER] if power is None else power, first)


def test_resist_berry_halves_the_estimate(make_pokemon):
    plain, att, dfn, mv = _estimate(make_pokemon, ("Bulbasaur", 30, "Overgrow", ["Vine Whip"]),
                                    ("Geodude", 30, "Sturdy", ["Tackle"]))
    berry, _, held, _ = _estimate(make_pokemon, ("Bulbasaur", 30, "Overgrow", ["Vine Whip"]),
                                  ("Geodude", 30, "Sturdy", ["Tackle"], {"item": "Rindo Berry"}))
    assert plain > 1 and berry == max(1, int(plain) // 2)
    assert held[idx_const.Item.ID] != 0, "the estimate ate the berry"


def test_resist_berry_only_halves_the_first_hit_of_the_estimate(make_pokemon):
    plain, att, dfn, mv = _estimate(make_pokemon, ("Machop", 30, "Guts", ["Double Kick"]),
                                    ("Rattata", 30, "Run Away", ["Tackle"]))
    berry, *_ = _estimate(make_pokemon, ("Machop", 30, "Guts", ["Double Kick"]),
                          ("Rattata", 30, "Run Away", ["Tackle"], {"item": "Chople Berry"}))
    hit = _hit(att, dfn, mv)
    assert plain == 2 * hit
    assert berry == max(1, hit // 2) + hit


def test_multi_hit_estimate_counts_the_expected_hits(make_pokemon):
    est, att, dfn, mv = _estimate(make_pokemon, ("Shellder", 30, "Shell Armor", ["Bullet Seed"]),
                                  ("Rattata", 30, "Run Away", ["Tackle"]))
    assert M.MEAN_HITS == 3.0
    assert est == 3 * _hit(att, dfn, mv)
    linked, att, dfn, mv = _estimate(make_pokemon, ("Shellder", 30, "Skill Link", ["Bullet Seed"]),
                                     ("Rattata", 30, "Run Away", ["Tackle"]))
    assert linked == 5 * _hit(att, dfn, mv)


def test_triple_kick_estimate_adds_the_three_kicks(make_pokemon):
    est, att, dfn, mv = _estimate(make_pokemon, ("Hitmontop", 30, "Intimidate", ["Triple Kick"]),
                                  ("Rattata", 30, "Run Away", ["Tackle"]))
    assert est == sum(_hit(att, dfn, mv, 10 * k) for k in (1, 2, 3)) > 0


def test_present_estimate_weighs_its_rolls(make_pokemon):
    est, att, dfn, mv = _estimate(make_pokemon, ("Delibird", 30, "Hustle", ["Present"]),
                                  ("Rattata", 30, "Run Away", ["Tackle"]))
    expected = sum(_hit(att, dfn, mv, p) * t / 10.0 for p, t in zip(M.PRESENT_POWERS, M.PRESENT_TENTHS))
    assert est == pytest.approx(expected) and est > 0


def test_beat_up_estimate_counts_healthy_members(make_pokemon):
    user = make_pokemon("Sneasel", 30, "Inner Focus", ["Beat Up"]).to_np()
    healthy = make_pokemon("Machop", 30, "Guts", ["Tackle"]).to_np()
    burned = make_pokemon("Geodude", 30, "Sturdy", ["Tackle"]).to_np()
    burned[idx_const.Pok.STATUS] = 4
    dfn = make_pokemon("Rattata", 30, "Run Away", ["Tackle"]).to_np()
    n = idx_const.POK_LEN
    party = np.zeros(6 * n, dtype=np.int32)
    party[:n], party[n:2 * n], party[2 * n:3 * n] = user, healthy, burned
    mv = user[idx_const.OFFSET_MOVE:idx_const.OFFSET_MOVE + idx_const.MOVE_STRIDE]
    est = M._estimate_move(user, dfn, mv, 0, False, 0, 0, party)[3]
    expected = sum(M.beat_up_base(p, dfn) * M.FIXED_ROLL // 100 for p in (user, healthy))
    assert est == expected > 0


def test_bide_estimate_is_what_it_would_release(make_pokemon):
    est, att, dfn, mv = _estimate(make_pokemon, ("Rattata", 30, "Run Away", ["Bide"]),
                                  ("Rattata", 30, "Run Away", ["Tackle"]))
    assert est == 0.0
    att[idx_const.Pok.VOL_STATUS] |= VolStatus.BIDE
    att[idx_const.Pok.DMG_TAKEN] = 17
    party = np.zeros(6 * idx_const.POK_LEN, dtype=np.int32)
    assert M._estimate_move(att, dfn, mv, 0, False, 0, 0, party)[3] == 34.0


_COUNTERS = {
    "sleep_counter": "SLEEP_COUNTER", "toxic_counter": "BADLY_POISON", "confusion": "CONFUSION_COUNTER",
    "dmg_taken": "DMG_TAKEN", "turns": "TURNS", "turns_active": "TURNS_ACTIVE",
    "protect_count": "PROTECT_COUNT", "trap": "TRAP_TURNS", "taunt": "TAUNT_TURNS", "encore": "ENCORE_TURNS",
    "disable": "DISABLE_TURNS", "yawn": "YAWN_TURNS", "perish": "PERISH_TURNS", "uproar": "UPROAR_TURNS",
    "consec": "CONSEC_COUNT", "consumed_item": "CONSUMED_ITEM", "knocked_off": "ITEM_KNOCKED_OFF",
    "ab_known": "AB_KNOWN", "semi_inv": "SEMI_INV_MOVE", "metronome": "METRONOME_COUNT", "sub_hp": "SUB_HP",
    "choice_locked": "CHOICE_LOCK", "embargo": "EMBARGO_TURNS", "heal_block": "HEAL_BLOCK_TURNS",
    "magnet_rise": "MAGNET_RISE_TURNS", "rampage": "RAMPAGE_TURNS", "stockpile": "STOCKPILE",
    "lock_on": "LOCK_ON_TURNS",
}


@pytest.mark.parametrize("feature", sorted(_COUNTERS))
def test_each_counter_reads_its_slot(make_pokemon, feature):
    """Setting one Pok slot lights up its own feature and no other counter"""
    pok = make_pokemon("Rattata", 30, "Run Away", ["Tackle"]).to_np()
    out = np.zeros(M.POK_LEN_NN, dtype=np.float32)
    M._write_pokemon(out, 0, pok)
    base = out.copy()
    pok[getattr(idx_const.Pok, _COUNTERS[feature])] += 8
    M._write_pokemon(out, 0, pok)
    changed = {M.POK_NAMES[i] for i in np.nonzero(out != base)[0]}
    assert changed == {feature}, changed
