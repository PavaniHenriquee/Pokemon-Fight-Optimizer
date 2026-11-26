"""Sets by split (WORTH_PLAN.md Step 4b): packages, the judge, the set search, the table, the party level"""
import json
from dataclasses import replace
from types import SimpleNamespace
import pytest
import SearchEngine.sets as S
import SearchEngine.set_table as T
from SearchEngine.packages import (
    Package, SUPPORT, HAND, CHOICE, LUCK_ITEMS, mined, hand_names, fits, packages_for, single_moves, support_for,
    frequent_status, lucky, fill_moves,
)
from SearchEngine.sets import (
    Budget, apply, as_set, judge, search, part_worths, targets, split_fights, choose_set, share_items,
    add_support, check_items, project_sets, row_key, GAUNTLET_SPLITS, CHAIN, _for_species, _candidates,
    candidate_parts, _full,
)
from SearchEngine.set_table import (
    rows_of, reference, build_row, _sample, _cost, _cache_from, _merge_log, _replace,
)
from SearchEngine.worth import is_status, worth, item_pool, move_pool
from DataBase.loader import moveDB, itemDB, abDB, pkDB
from NeuralNetwork.scenarios import TRAINERS, SPLITS, is_boss

TINY = Budget(iterations=3, repeats=1, screen=1, keep=2, rounds=2, damaging=4, shortlist=3, support_samples=0)


def _mon(name, level, ability, moves, **kw):
    return {"name": name, "gender": "Male", "level": level, "ability": ability, "nature": "Jolly", "moves": moves,
            **kw}


def fake_battle(mon, _target, _iterations, _seed):
    """A judge score that only Rest + Sleep Talk together and Leftovers raise"""
    moves = set(mon["moves"])
    score = 0.1 * len(moves)
    if {"Rest", "Sleep Talk"} <= moves:
        score += 1.0
    if mon.get("item") == "Leftovers":
        score += 0.2
    return score


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(S, "_battle", fake_battle)


# ─── packages ───────────────────────────────────────────────────────────────────

def test_hand_list_names_exist():
    """Every move, item and ability the hand lists name is in the databases (a typo would drop it silently)"""
    moves, items, abilities = hand_names()
    assert not (moves - set(moveDB)), sorted(moves - set(moveDB))
    assert not (items - set(itemDB)), sorted(items - set(itemDB))
    assert not (abilities - set(abDB)), sorted(abilities - set(abDB))


def test_mining_finds_the_designers_pairs():
    """TrainerDB's sets carry Reflect with Light Screen and Rest with Sleep Talk; every mined package has a
    move, and two moves together include a status move"""
    found = mined()
    assert Package(("Light Screen", "Reflect")) in found
    assert Package(("Rest", "Sleep Talk")) in found
    for p in found:
        assert p.moves
        if len(p.moves) >= 2 and p.item is None and not p.abilities:
            assert any(is_status(m) for m in p.moves)
    assert set(frequent_status()) <= {m for m in moveDB if is_status(m)}


def test_a_package_fits_only_with_its_parts_and_ability():
    """Every part in the pools, and the ability when it names one"""
    orb = Package(("Facade",), "Toxic Orb", ("Guts",))
    assert fits(orb, "Guts", {"Facade", "Tackle"}, {"Toxic Orb"})
    assert not fits(orb, "Keen Eye", {"Facade"}, {"Toxic Orb"})
    assert not fits(orb, "Guts", {"Tackle"}, {"Toxic Orb"})
    assert not fits(orb, "Guts", {"Facade"}, {"Leftovers"})


def test_power_herb_goes_with_a_two_turn_move():
    """A pool with Solar Beam and a reachable Power Herb gets that package, Hyper Beam doesn't"""
    out = packages_for("Overgrow", ["Solar Beam", "Hyper Beam", "Tackle"], {"Power Herb": 1})
    assert Package(("Solar Beam",), "Power Herb") in out
    assert Package(("Hyper Beam",), "Power Herb") not in out


def test_singles_keep_the_damaging_shortlist_and_known_status_moves():
    """The damaging moves passed in, then status moves the lists know; a junk status move stays out"""
    pool = ["Earthquake", "Swords Dance", "Stealth Rock", "Splash"]
    out = single_moves("Sand Veil", pool, ["Earthquake"])
    assert out[0] == "Earthquake" and {"Swords Dance", "Stealth Rock"} <= set(out)
    assert "Splash" not in out


def test_support_packages_need_the_pool():
    """Reflect + Light Screen + Light Clay only with all three"""
    clay = Package(("Light Screen", "Reflect"), "Light Clay")
    assert clay in support_for("Levitate", ["Reflect", "Light Screen"], {"Light Clay": 1})
    assert clay not in support_for("Levitate", ["Reflect"], {"Light Clay": 1})
    assert all(p in SUPPORT for p in support_for("Levitate", list(moveDB), {i: 1 for i in itemDB}))


# ─── swaps ──────────────────────────────────────────────────────────────────────

FOUR = as_set(["Tackle", "Ember", "Scratch", "Leer"], None)


def test_a_package_keeps_its_moves_already_there():
    """Adding Sleep Talk to a set with Rest never drops Rest, and the other three take turns going"""
    s = as_set(["Rest", "Tackle", "Ember", "Scratch"], None)
    out = apply(s, Package(("Rest", "Sleep Talk")))
    assert len(out) == 3 and all({"Rest", "Sleep Talk"} <= set(m) and len(m) == 4 for m, _ in out)


def test_only_package_is_the_whole_move_list():
    """Fake Out + Last Resort: two moves, the item stays"""
    out = apply((FOUR[0], "Leftovers"), Package(("Fake Out", "Last Resort"), only=True))
    assert out == [(("Fake Out", "Last Resort"), "Leftovers")]


def test_ranks_keep_the_best_moves():
    """With move ranks, a two-move package drops the two least worth"""
    ranks = {"Tackle": 0.3, "Ember": 0.1, "Scratch": 0.0, "Leer": 0.5}
    out = apply(FOUR, Package(("Rest", "Sleep Talk")), ranks)
    assert out == [(("Leer", "Rest", "Sleep Talk", "Tackle"), None)]


# ─── targets and the judge ──────────────────────────────────────────────────────

def test_targets_by_split():
    """A gauntlet split has one target per boss with its whole team, a later split chains of CHAIN of a boss's
    Pokemon in team order; the weights add up to the fights'"""
    fights = split_fights("Gardenia")
    assert all(is_boss(t) for t, _ in fights)
    tg = targets(fights, "Gardenia")
    assert "Gardenia" in GAUNTLET_SPLITS and len(tg) == len(fights)
    assert sum(t[0] for t in tg) == pytest.approx(sum(w for _, w in fights))
    team = TRAINERS["Gym Leader Volkner 1"]["team"]
    chains = targets([("Gym Leader Volkner 1", 3)], "Volkner")
    assert sorted(p["name"] for t in chains for p in t[1]) == sorted(p["name"] for p in team)
    assert all(1 <= len(t[1]) <= CHAIN and not t[2] for t in chains)
    assert len(chains) == -(-len(team) // CHAIN)
    assert sum(t[0] for t in chains) == pytest.approx(3)


def test_a_real_judge_battle_scores_between_0_and_2():
    """One short MCTS-played duel (JIT off, a few iterations): taken share plus HP left"""
    tg = targets([("Gym Leader Roark 1", 3)], "Maylene")[:1]
    score = S._battle(_mon("Garchomp", 60, "Sand Veil", ["Earthquake", "Dragon Claw"]), tg[0], 3, 1)
    assert 0.0 <= score <= 2.0


@pytest.mark.usefixtures("fake")
def test_judge_is_cached(monkeypatch):
    """The same set and targets read the cache, no battle"""
    cache = {}
    mon = _mon("Garchomp", 60, "Sand Veil", ["Rest", "Sleep Talk"])
    tg = targets([("Gym Leader Volkner 1", 3)], "Volkner")
    first = judge(mon, tg, TINY, cache)
    monkeypatch.setattr(S, "_battle", lambda *a: pytest.fail("played a cached judgment"))
    assert judge(mon, tg, TINY, cache) == first and len(cache) == 1


# ─── the search ─────────────────────────────────────────────────────────────────

@pytest.mark.usefixtures("fake")
def test_search_finds_a_package_single_swaps_cant():
    """Rest or Sleep Talk alone are worth nothing; only the package finds them, Leftovers is a single swap"""
    tg = targets([("Gym Leader Volkner 1", 3)], "Volkner")
    singles = ["Rest", "Sleep Talk"]
    pkg = [Package(("Rest", "Sleep Talk"))]
    best, full, _ = search(_mon("Garchomp", 60, "Sand Veil", []), FOUR, singles, pkg, [None, "Leftovers"], tg,
                           TINY, {})
    assert {"Rest", "Sleep Talk"} <= set(best[0]) and best[1] == "Leftovers"
    assert full[best] == max(full.values())
    alone, _, _ = search(_mon("Garchomp", 60, "Sand Veil", []), FOUR, singles, [], [None], tg, TINY, {})
    assert not {"Rest", "Sleep Talk"} <= set(alone[0])


@pytest.mark.usefixtures("fake")
def test_part_worths_price_each_move_and_the_item():
    """Sleep Talk is worth more than a filler move, Leftovers has a worth, a share between 0 and 1"""
    tg = targets([("Gym Leader Volkner 1", 3)], "Volkner")
    mon = _mon("Garchomp", 60, "Sand Veil", [])
    best, full, screened = search(mon, FOUR, ["Rest", "Sleep Talk"], [Package(("Rest", "Sleep Talk"))],
                                  [None, "Leftovers"], tg, TINY, {})
    moves, item = part_worths(mon, best, full, screened, tg, TINY, {})
    filler = [m for m in best[0] if m not in ("Rest", "Sleep Talk")]
    assert moves["Sleep Talk"] > max(moves[m] for m in filler)
    assert 0.0 < item <= 1.0


@pytest.mark.usefixtures("fake")
def test_choose_set_reads_a_table_row():
    """A row's sets the member can have are judged with it; one with a move outside its pool is dropped"""
    gible = _mon("Gible", 20, "Sand Veil", ["Tackle", "Sand Attack", "Dragon Rage", "Sandstorm"])
    good = {"moves": ["Crunch", "Earthquake", "Outrage", "Rock Climb"], "item": "Leftovers",
            "move_worth": {"Crunch": 0.1, "Earthquake": 0.5, "Outrage": 0.3, "Rock Climb": 0.0}, "item_worth": 0.1}
    bad = {"moves": ["Earthquake", "Spore"], "item": None}
    rows = {row_key("Garchomp", "Sand Veil", "Volkner"): [bad, good]}
    c = choose_set(gible, "Volkner", [("Gym Leader Volkner 1", 3)], {"Leftovers": 1}, TINY, {}, rows=rows)
    assert c["source"] == "table" and c["mon"]["name"] == "Garchomp"
    assert set(c["mon"]["moves"]) == set(good["moves"]) and c["move_worth"]["Earthquake"] == 0.5
    assert all("Spore" not in s[0] for _, s in c["ranked"])


_NET = SimpleNamespace(path="stand_in.npz")  # a stand-in for worth's network: only its name is read here


def _no_judging(*_args, **_kw):
    raise AssertionError("judged a set")


def test_table_set_takes_the_rows_best_fitting_set(monkeypatch):
    """With the network a row's best set is taken as it is, with its move worths and no judge battle. An entry
    with a move outside the member's pool or an item the run lacks is skipped"""
    monkeypatch.setattr(S, "_battle", _no_judging)
    gible = _mon("Gible", 20, "Sand Veil", ["Tackle", "Sand Attack", "Dragon Rage", "Sandstorm"])
    moves = ["Crunch", "Earthquake", "Outrage", "Rock Climb"]
    good = {"moves": moves, "item": "Leftovers", "score": 1.2, "item_worth": 0.1,
            "move_worth": {"Crunch": 0.1, "Earthquake": 0.5, "Outrage": 0.3, "Rock Climb": 0.0}}
    spore = {"moves": ["Earthquake", "Spore"], "item": None, "score": 1.9}
    band = {"moves": moves, "item": "Choice Band", "score": 1.5}
    rows = {row_key("Garchomp", "Sand Veil", "Volkner"): [spore, band, good]}
    c = S.table_set(gible, "Volkner", [("Gym Leader Volkner 1", 3)], {"Leftovers": 1}, rows=rows)
    assert c["source"] == "table" and c["mon"]["name"] == "Garchomp"
    assert set(c["mon"]["moves"]) == set(moves) and c["mon"]["item"] == "Leftovers"
    assert c["move_worth"]["Earthquake"] == 0.5 and c["item_worth"] == 0.1
    assert [s for _, s in c["ranked"]] == [as_set(moves, "Leftovers")]


def test_table_set_without_a_row_keeps_the_projected_moves(monkeypatch):
    """No row entry fits: the projected moves without luck, no item it doesn't hold, and no judge battle"""
    monkeypatch.setattr(S, "_battle", _no_judging)
    gible = _mon("Gible", 20, "Sand Veil", ["Tackle", "Sand Attack", "Dragon Rage", "Sandstorm"])
    c = S.table_set(gible, "Volkner", [("Gym Leader Volkner 1", 3)], {"Leftovers": 1}, rows={})
    assert c["source"] == "moves" and c["mon"]["name"] == "Garchomp" and c["mon"]["item"] is None
    assert 1 <= len(c["mon"]["moves"]) <= 4 and "Sand Attack" not in c["mon"]["moves"]
    assert c["ranked"] == [(0.0, as_set(c["mon"]["moves"], None))]


def test_project_sets_with_the_network_reads_the_table(monkeypatch):
    """worth's network: every member's set comes from table_set, none is judged or searched"""
    monkeypatch.setattr(S, "choose_set", _no_judging)
    monkeypatch.setattr(S, "_battle", _no_judging)
    party = [_mon("Gible", 20, "Sand Veil", ["Tackle", "Dragon Rage"]), _mon("Shinx", 14, "Intimidate", ["Spark"])]
    out = project_sets(party, "Volkner", [("Gym Leader Volkner 1", 3)], TINY, {}, rows={}, net=_NET)
    assert [m["name"] for m in out] == ["Garchomp", "Luxray"]
    assert [m["set_source"] for m in out] == ["moves", "moves"]


def test_team_checks_search_with_the_network(monkeypatch):
    """The item check's sub-battles are searched with worth's network and cached under their own keys"""
    nets = []

    def value(_mine, _foes, _terrain, _iterations, _seed, net=None):
        nets.append(net)
        return 0.5
    monkeypatch.setattr(S, "_search_value", value)
    moves = ("Earthquake", "Outrage")
    with_net, rollouts, net = {}, {}, _NET
    for cache, searcher in ((with_net, net), (rollouts, None)):
        a = _chosen("Garchomp", [(1.8, (moves, "Choice Band")), (1.7, (moves, "Leftovers"))])
        check_items([a], [("Gym Leader Volkner 1", 3)], {"Choice Band": 1, "Leftovers": 1},
                    Budget(support_samples=2), cache, samples=8, iterations=5, net=searcher)
    assert nets and nets.count(net) == len(nets) // 2 and nets.count(None) == len(nets) // 2
    assert with_net and not set(with_net) & set(rollouts)


@pytest.mark.usefixtures("fake")
def test_choose_set_searches_without_a_row():
    """No row: a search from the coverage set, up to four moves from the pool"""
    gible = _mon("Gible", 20, "Sand Veil", ["Tackle", "Sand Attack", "Dragon Rage", "Sandstorm"])
    c = choose_set(gible, "Volkner", [("Gym Leader Volkner 1", 3)], {"Leftovers": 1}, TINY, {}, rows={})
    assert c["source"] == "search" and 1 <= len(c["mon"]["moves"]) <= 4
    assert set(c["mon"]["moves"]) <= set(c["pool"])
    assert c["mon"]["item"] == "Leftovers" and set(c["move_worth"]) == set(c["mon"]["moves"])


# ─── party level ────────────────────────────────────────────────────────────────

def _chosen(name, ranked):
    first = ranked[0][1]
    return {"mon": _mon(name, 50, "Sand Veil", list(first[0]), item=first[1]), "ranked": ranked,
            "move_worth": {m: 0.1 for m in first[0]}, "item_worth": 0.1, "pool": list(first[0]), "source": "search"}


def test_one_copy_item_goes_to_the_member_that_loses_most():
    """Both want the one Choice Band; the one that loses more without it keeps it, the other its next set"""
    moves = ("Earthquake",)
    a = _chosen("Garchomp", [(1.8, (moves, "Choice Band")), (1.2, (moves, None))])
    b = _chosen("Luxray", [(1.5, (moves, "Choice Band")), (1.45, (moves, "Leftovers"))])
    share_items([a, b], {"Choice Band": 1, "Leftovers": 2})
    assert a["mon"]["item"] == "Choice Band" and b["mon"]["item"] == "Leftovers"
    a2 = _chosen("Garchomp", [(1.8, (moves, "Choice Band")), (1.2, (moves, None))])
    b2 = _chosen("Luxray", [(1.5, (moves, "Choice Band")), (1.45, (moves, "Leftovers"))])
    share_items([b2, a2], {"Choice Band": 1, "Leftovers": 2})
    assert a2["mon"]["item"] == "Choice Band" and b2["mon"]["item"] == "Leftovers"


def test_a_member_with_no_set_left_holds_nothing():
    """Its only judged set needs the item already given away"""
    moves = ("Earthquake",)
    a = _chosen("Garchomp", [(1.8, (moves, "Choice Band"))])
    b = _chosen("Luxray", [(1.5, (moves, "Choice Band"))])
    share_items([a, b], {"Choice Band": 1})
    assert a["mon"]["item"] == "Choice Band" and b["mon"]["item"] is None and b["item_worth"] is None


def test_support_set_stays_when_the_sub_battles_rise(monkeypatch):
    """A Stealth Rock that raises every sub-battle's value replaces the least worth move"""
    def value(mine, *_args):
        return 0.5 + 0.2 * sum("Stealth Rock" in m["moves"] for m in mine)
    monkeypatch.setattr(S, "_search_value", value)
    base = ["Earthquake", "Outrage", "Crunch", "Roar"]
    a = _chosen("Garchomp", [(1.8, (as_set(base, None)[0], None))])
    a["move_worth"] = {"Earthquake": 0.5, "Outrage": 0.3, "Crunch": 0.1, "Roar": 0.0}
    a["pool"] = base + ["Stealth Rock"]
    b = _chosen("Luxray", [(1.5, (("Spark",), None))])
    budget = Budget(support_samples=2)
    add_support([a, b], [("Gym Leader Volkner 1", 3)], {}, budget, {}, samples=8, iterations=5)
    assert "Stealth Rock" in a["mon"]["moves"] and "Roar" not in a["mon"]["moves"]
    assert a["support"] == ["Stealth Rock"] and a["move_worth"]["Stealth Rock"] is None


@pytest.mark.usefixtures("fake")
def test_project_sets_marks_each_member():
    """Every member comes back projected with its set and where the set came from; tick once per member"""
    party = [_mon("Gible", 20, "Sand Veil", ["Tackle", "Dragon Rage"]), _mon("Shinx", 14, "Intimidate", ["Spark"])]
    ticks = []
    out = project_sets(party, "Volkner", [("Gym Leader Volkner 1", 3)], TINY, {}, tick=lambda: ticks.append(1),
                       rows={})
    assert [m["name"] for m in out] == ["Garchomp", "Luxray"] and len(ticks) == 2
    assert all(m["set_source"] == "search" and 1 <= len(m["moves"]) <= 4 for m in out)


@pytest.mark.usefixtures("fake")
def test_worth_stops_inside_a_set_search():
    """stop() during a later split's set choice ends worth() with None"""
    party = [_mon("Gible", 20, "Sand Veil", ["Tackle", "Dragon Rage"])]
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3
    assert worth(party, "Gym Leader Roark 1", "Chimchar", "Male", fights=[("Gym Leader Volkner 1", 3)],
                 samples=2, iterations=5, stop=stop, set_budget=TINY, set_rows={}) is None


# ─── the table ──────────────────────────────────────────────────────────────────

def test_table_rows_are_species_reachable_by_the_split():
    """Every row names a PkDB species and one of its abilities; the Champion's rows are projected forms"""
    for split in (SPLITS[0], SPLITS[-1]):
        rows = rows_of(split)
        assert rows and all(sp in pkDB and ab in pkDB[sp]["abilities"] for sp, ab in rows)
    assert ("Garchomp", "Sand Veil") in rows_of("Champion") and ("Gible", "Sand Veil") not in rows_of("Champion")


@pytest.mark.usefixtures("fake")
def test_build_row_ranks_sets_best_first():
    """At most Budget.shortlist entries: the search's best first, the only one with worths, then the best set of
    each other item (up to Budget.item_alts) and the rest, each group by score"""
    entries = build_row("Garchomp", "Sand Veil", "Gardenia", TINY)
    assert 1 <= len(entries) <= TINY.shortlist
    k, items = 1, {entries[0]["item"]}
    while k < len(entries) and k <= TINY.item_alts and entries[k]["item"] not in items:
        items.add(entries[k]["item"])
        k += 1
    for group in (entries[1:k], entries[k:]):
        assert [e["score"] for e in group] == sorted((e["score"] for e in group), reverse=True)
    assert "move_worth" in entries[0] and all("move_worth" not in e for e in entries[1:])
    ref = reference("Garchomp", "Sand Veil", "Gardenia")
    assert ref["nature"] == "Hardy" and ref["moves"] == []
    assert item_pool([], "Volkner")


def test_item_check_switches_when_the_sub_battles_rise(monkeypatch):
    """Choice Band won the duels, but the sub-battles with Leftovers are better: the check switches, frees the
    Band, and records what it compared"""
    def value(mine, *_args):
        return 0.5 + 0.1 * sum(m.get("item") == "Leftovers" for m in mine)
    monkeypatch.setattr(S, "_search_value", value)
    moves = ("Earthquake", "Outrage")
    a = _chosen("Garchomp", [(1.8, (moves, "Choice Band")), (1.7, (moves, "Leftovers"))])
    b = _chosen("Luxray", [(1.5, (("Spark",), None))])
    check_items([a, b], [("Gym Leader Volkner 1", 3)], {"Choice Band": 1, "Leftovers": 1}, Budget(support_samples=2),
                {}, samples=8, iterations=5)
    assert a["mon"]["item"] == "Leftovers" and a["item_check"]["to"] == "Leftovers" and a["item_worth"] is None
    assert a["item_check"]["alt"] > a["item_check"]["base"]
    assert b["mon"]["item"] is None and "item_check" not in b  # no other item judged


def test_item_check_keeps_the_set_when_nothing_rises(monkeypatch):
    """Equal sub-battles: the duel's pick stays"""
    monkeypatch.setattr(S, "_search_value", lambda *_args: 0.5)
    moves = ("Earthquake", "Outrage")
    a = _chosen("Garchomp", [(1.8, (moves, "Choice Band")), (1.7, (moves, "Leftovers"))])
    check_items([a], [("Gym Leader Volkner 1", 3)], {"Choice Band": 1, "Leftovers": 1}, Budget(support_samples=2),
                {}, samples=8, iterations=5)
    assert a["mon"]["item"] == "Choice Band"


@pytest.mark.usefixtures("fake")
def test_build_row_keeps_other_items_and_logs_trials():
    """A row has a set with another item than the best's, and the trial log names each last-round swap"""
    record = {}
    entries = build_row("Garchomp", "Sand Veil", "Gardenia", TINY, record=record)
    assert any(e["item"] != entries[0]["item"] for e in entries[1:])
    assert record["row"] == row_key("Garchomp", "Sand Veil", "Gardenia") and record["rounds"]
    first = record["rounds"][0]
    assert first["from"][0] == sorted(first["from"][0]) and len(first["from_scores"]) == 3
    assert all(t[0][0] in ("move", "item", "package", "fill") and len(t) == 6
               for r in record["rounds"] for t in r["trials"])
    assert record["judged"][0][2] == max(j[2] for j in record["judged"])


def test_sample_spreads_over_the_rows():
    """n rows spread over the list, all when n is 0 or too big"""
    rows = list(range(10))
    assert _sample(rows, 3) == [0, 3, 6] and _sample(rows, 0) == rows and _sample(rows, 20) == rows


def test_species_items_are_tried_only_on_their_species():
    """Adamant Orb on a Dialga, never on a Garchomp; Thick Club on Marowak"""
    assert _for_species("Adamant Orb", "Dialga") and not _for_species("Adamant Orb", "Garchomp")
    assert _for_species("Thick Club", "Marowak") and _for_species("Leftovers", "Garchomp")


def test_luck_is_never_proposed():
    """Evasion, the foe's accuracy, one-hit KOs and items that work by chance: not a single, not in a package,
    not an item to try"""
    assert lucky("Double Team") and lucky("Sand Attack") and lucky("Sheer Cold") and not lucky("Ice Beam")
    assert {"Quick Claw", "Focus Band"} <= set(LUCK_ITEMS)
    pool = ["Double Team", "Minimize", "Sand Attack", "Sheer Cold", "Ice Beam", "Rest", "Sleep Talk"]
    assert not any(lucky(m) for m in single_moves("Snow Cloak", pool, ["Sheer Cold", "Ice Beam"]))
    every = {i: 1 for i in itemDB}
    for p in packages_for("Snow Cloak", list(moveDB), every):
        assert not any(lucky(m) for m in p.moves) and p.item not in LUCK_ITEMS
    base = reference("Glaceon", "Snow Cloak", "Candice")
    foes = [p for t, _ in split_fights("Candice") for p in TRAINERS[t]["team"]]
    _, _, items = candidate_parts(base, ["Ice Beam"], every, foes, TINY)
    assert not set(items) & set(LUCK_ITEMS)


def test_a_choice_set_has_no_status_move():
    """No swap makes a Choice set with a status move, and the hand list doesn't Trick a Choice item"""
    s = as_set(["Earthquake", "Outrage", "Stone Edge", "Fire Fang"], "Choice Band")
    cands = _candidates(s, ["Crunch", "Toxic"], [Package(("Trick",), "Choice Scarf")], list(CHOICE) + [None])
    assert all(c[1] not in CHOICE or not any(is_status(m) for m in c[0]) for c in cands)
    assert (s[0], "Choice Scarf") in cands and any("Crunch" in c[0] for c in cands)
    assert any("Toxic" in c[0] for c in _candidates((s[0], None), ["Toxic"], [], []))
    assert not any(p.item in CHOICE for p in HAND)


@pytest.mark.usefixtures("fake")
def test_prescreen_passes_only_its_best_to_the_screen():
    """With a prescreen of 1, a round screens one candidate: the package still wins on its first look"""
    tg = targets([("Gym Leader Volkner 1", 3)], "Volkner")
    budget = Budget(iterations=3, repeats=1, screen=2, keep=2, rounds=1, damaging=4, prescreen=1)
    best, _, screened = search(_mon("Garchomp", 60, "Sand Veil", []), FOUR, ["Rest", "Sleep Talk"],
                               [Package(("Rest", "Sleep Talk"))], [None, "Leftovers"], tg, budget, {})
    assert len(screened) == 1 and {"Rest", "Sleep Talk"} <= set(best[0])


def test_bulky_rows_with_big_pools_come_first():
    """Blissey's row is estimated costlier than Ninjask's in the same split, and a later split's than Roark's"""
    assert _cost(("Blissey", "Natural Cure", "Volkner")) > _cost(("Ninjask", "Speed Boost", "Volkner"))
    assert _cost(("Blissey", "Natural Cure", "Volkner")) > _cost(("Chansey", "Natural Cure", "Roark"))


def test_technician_singles_skip_a_power_that_isnt_a_number():
    """Low Kick's power is "weight" in MoveDB: Technician's rule passes over it, keeps its weak moves"""
    out = single_moves("Technician", ["Low Kick", "Bullet Punch", "Close Combat"], [])
    assert "Bullet Punch" in out and "Low Kick" not in out and "Close Combat" not in out


def test_a_free_slot_tries_every_fill_move():
    """A three-move set tries each fill move in its free slot, a status move no list names too; a full set
    doesn't, and luck never fills a slot"""
    three = as_set(["Tackle", "Poison Sting", "Bug Bite"], None)
    fill = fill_moves(["Tackle", "Poison Sting", "Bug Bite", "String Shot", "Double Team"])
    assert "String Shot" in fill and "Double Team" not in fill
    four = as_set(list(three[0]) + ["String Shot"], None)
    assert _candidates(three, [], [], [], fill) == {four: ("fill", "String Shot")}
    assert not _candidates(FOUR, [], [], [], fill_moves(["Harden"]))


def three_moves_battle(mon, _target, _iterations, _seed):
    """A judge score only a set of exactly three moves gets: no swap from four moves makes one"""
    return 1.0 if len(mon["moves"]) == 3 else 0.1 * len(mon["moves"])


def test_a_shorter_set_judged_for_a_worth_never_becomes_the_best(monkeypatch):
    """The move worths judge the set without each move; a three-move set scores higher but has a free slot, so
    the row's best keeps four moves and no entry is shorter, though the log keeps the three-move judgments"""
    monkeypatch.setattr(S, "_battle", three_moves_battle)
    monkeypatch.setattr(T, "candidate_parts", lambda *_args: ([], [], [None]))
    record = {}
    entries = build_row("Garchomp", "Sand Veil", "Gardenia", TINY, record=record)
    assert all(len(e["moves"]) == 4 for e in entries)
    assert set(entries[0]["move_worth"]) == set(entries[0]["moves"])
    assert any(len(j[0]) == 3 and j[2] > entries[0]["score"] for j in record["judged"])


def fewer_moves_battle(mon, _target, _iterations, _seed):
    """A judge score every added move lowers, so no swap that adds one ever gains"""
    return 1.0 - 0.2 * len(mon["moves"])


def test_a_short_start_set_fills_every_slot(monkeypatch):
    """A start set with free slots takes a move into each, the best of each round, though every one costs
    score"""
    monkeypatch.setattr(S, "_battle", fewer_moves_battle)
    monkeypatch.setattr(T, "choose_moves", lambda mon, pool, foes: (pool[:1], None))
    entries = build_row("Garchomp", "Sand Veil", "Gardenia", replace(TINY, rounds=4))
    assert len(entries[0]["moves"]) == 4 and all(len(e["moves"]) == 4 for e in entries)


def test_ditto_always_knows_transform(monkeypatch):
    """No moves at all is impossible: Ditto's only move is in its set even when the judge likes Struggle
    more"""
    monkeypatch.setattr(S, "_battle", fewer_moves_battle)
    entries = build_row("Ditto", "Limber", "Wake", TINY)
    assert entries and all(e["moves"] == ["Transform"] for e in entries)


def test_fake_out_last_resort_is_short_on_purpose():
    """Last Resort needs every other move used, so its package's two-move set counts as full"""
    assert _full((("Fake Out", "Last Resort"), None), 4)
    assert not _full((("Fake Out", "Tackle"), None), 4) and _full((("Transform",), None), 1)


def test_choose_set_takes_a_full_set_over_a_shorter_one(monkeypatch):
    """The member's own two moves score higher than the row's four-move set, but a set with free slots isn't
    chosen, nor handed out to the item sharing"""
    monkeypatch.setattr(S, "_battle", fewer_moves_battle)
    gible = _mon("Gible", 20, "Sand Veil", ["Tackle", "Dragon Rage"])
    four = {"moves": ["Crunch", "Earthquake", "Outrage", "Rock Climb"], "item": None,
            "move_worth": {"Crunch": 0.1, "Earthquake": 0.5, "Outrage": 0.3, "Rock Climb": 0.1},
            "item_worth": None}
    rows = {row_key("Garchomp", "Sand Veil", "Volkner"): [four]}
    c = choose_set(gible, "Volkner", [("Gym Leader Volkner 1", 3)], {}, TINY, {}, rows=rows)
    assert set(c["mon"]["moves"]) == set(four["moves"]) and all(len(s[0]) == 4 for _, s in c["ranked"])


@pytest.mark.usefixtures("fake")
def test_a_row_replays_from_its_trial_log_line(monkeypatch):
    """Rebuilt with the cache its log line gives, a row plays no battle and comes out the same"""
    record = {}
    entries = build_row("Garchomp", "Sand Veil", "Gardenia", TINY, record=record)
    record = json.loads(json.dumps(record))  # as the log keeps it
    cache = _cache_from(record, TINY)
    monkeypatch.setattr(S, "_battle", lambda *_args: pytest.fail("played a battle the log had"))
    again = {}
    assert build_row("Garchomp", "Sand Veil", "Gardenia", TINY, cache=cache, record=again) == entries
    assert again["judged"] == record["judged"]


def test_a_seed_the_search_cant_reach_still_wins(monkeypatch):
    """A seed (a set the last build judged) that beats the search's best is where the search goes on from, so
    a rule change that sends the search another way keeps the better set; a seed the rules now forbid (an item
    that isn't a candidate, like a luck item) isn't judged"""
    monkeypatch.setattr(T, "candidate_parts", lambda *_args: ([], [], [None]))
    monkeypatch.setattr(S, "_battle", lambda mon, *_args: 0.1 * len(mon["moves"]))
    record = {}
    build_row("Garchomp", "Sand Veil", "Gardenia", TINY, record=record)
    start = record["rounds"][0]["from"][0]
    base = reference("Garchomp", "Sand Veil", "Gardenia")
    extra = next(m for m in move_pool(base, "Garchomp", 0, base["level"], "Gardenia")
                 if m not in start and not lucky(m))
    better = as_set(start[:3] + [extra], None)

    def battle(mon, *_args):
        if mon.get("item") == "Quick Claw":
            return 2.0
        return 1.5 if extra in mon["moves"] else 0.1 * len(mon["moves"])
    monkeypatch.setattr(S, "_battle", battle)
    again = {}
    entries = build_row("Garchomp", "Sand Veil", "Gardenia", TINY, record=again,
                        seeds=[better, as_set(start, "Quick Claw")])
    assert record["judged"][0][2] == 0.4 and entries[0]["moves"] == list(better[0])
    assert entries[0]["score"] == 1.5 and all(j[1] != "Quick Claw" for j in again["judged"])


@pytest.mark.usefixtures("fake")
def test_choose_set_prices_a_table_set_that_isnt_the_rows_best():
    """The member's best is a row's later set, which has no worths in the row: they're judged with the member,
    as a search's would be"""
    gible = _mon("Gible", 20, "Sand Veil", ["Tackle", "Dragon Rage"])
    first = {"moves": ["Crunch", "Earthquake"], "item": None,
             "move_worth": {"Crunch": 0.1, "Earthquake": 0.5}, "item_worth": None}
    later = {"moves": ["Crunch", "Earthquake", "Outrage", "Rock Climb"], "item": "Leftovers"}
    rows = {row_key("Garchomp", "Sand Veil", "Volkner"): [first, later]}
    c = choose_set(gible, "Volkner", [("Gym Leader Volkner 1", 3)], {"Leftovers": 1}, TINY, {}, rows=rows)
    assert set(c["mon"]["moves"]) == set(later["moves"]) and c["mon"]["item"] == "Leftovers"
    assert all(w is not None and 0.0 < w <= 1.0 for w in c["move_worth"].values())
    assert 0.0 < c["item_worth"] <= 1.0


def test_a_redo_takes_each_rows_old_line_place(tmp_path):
    """Merging a redo: a redone row's line replaces its old one in place, the others stay"""
    path = str(tmp_path / "trials.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for row in ("a", "b", "c"):
            f.write(json.dumps({"row": row, "seconds": 1.0, "v": 1}) + "\n")
    _merge_log(path, {"b": json.dumps({"row": "b", "seconds": 2.0, "v": 2})})
    with open(path, "r", encoding="utf-8") as f:
        got = [json.loads(line) for line in f]
    assert [(r["row"], r["v"]) for r in got] == [("a", 1), ("b", 2), ("c", 1)]


def test_a_save_waits_out_a_file_held_for_a_moment(monkeypatch, tmp_path):
    """Windows refuses to replace a file another process is reading (git, an editor): the replace is tried
    again instead of stopping the build"""
    real, calls = T.os.replace, []

    def held_once(src, dst):
        calls.append(dst)
        if len(calls) == 1:
            raise PermissionError(5, "Access is denied")
        real(src, dst)
    monkeypatch.setattr(T.os, "replace", held_once)
    monkeypatch.setattr(T.time, "sleep", lambda _s: None)
    src, dst = tmp_path / "a.tmp", tmp_path / "a"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")
    _replace(str(src), str(dst))
    assert len(calls) == 2 and dst.read_text(encoding="utf-8") == "new"
