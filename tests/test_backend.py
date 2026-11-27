"""FastAPI endpoints and the tree serializer the frontend depends on.
The real UserData/box.json and nuzlocke.json are never written: their paths point to temp files."""
import json
import os
import sys
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend import main
from Utils.memory import physical_memory
from backend.serializer import serialize_node, opp_move_label, battle_sprite, own_species
from SearchEngine.models import (
    GameState, Node, reconstruct_battle_array, OPP_DIDNT_MOVE, OPP_STRUGGLED, OPP_SWITCHED,
    OPP_USED_ITEM, OPP_TURN_BITS,
)
from SearchEngine.my_mcts import mcts_loop
from DataBase.AbilitiesDB import AbilityNames
from DataBase.PkDB import PokemonName
from Models.helper import Gender, Types, ActionType
from Models.idx_const import Pok, POK_LEN, Move, DEFAULT_WORTH, WORTH_CAP
from Engine.battle import turn_sim
from battle_driver import build_scenario, pok_slice, move_slice

TEAM_MEMBER = {
    "name": "Charmander", "gender": "Male", "level": 5, "ability": "Blaze",
    "nature": "Hardy", "moves": ["Scratch", "Growl", "Ember", ""], "item": "Oran Berry",
}
OPP_MEMBER = {
    "name": "Squirtle", "gender": "Male", "level": 5, "ability": "Torrent",
    "nature": "Hardy", "moves": ["Tackle", "Tail Whip", "", ""],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    """TestClient with the box and the run redirected to temp files and no leftover session"""
    monkeypatch.setattr(main, "_BOX_PATH", str(tmp_path / "box.json"))
    monkeypatch.setattr(main, "_NUZLOCKE_PATH", str(tmp_path / "nuzlocke.json"))
    monkeypatch.setattr(main, "_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(main, "_session", None)
    monkeypatch.setattr(main, "_worth_job", None)
    monkeypatch.setattr(main, "_party_job", None)
    monkeypatch.setattr(main, "_worth_cache", None)  # its file sits next to the redirected box
    # Rollouts: with JIT off a network leaf takes about 30 ms. The network's own tests set it
    monkeypatch.setattr(main, "_app_net", lambda: None)
    with TestClient(main.app) as c:
        yield c
    sess = main._session  # pylint: disable=protected-access
    if sess is not None:
        sess.stop_event.set()
        if sess.thread is not None:
            sess.thread.join(10)


def _wait(sess):
    sess.thread.join(60)
    assert not sess.thread.is_alive(), "MCTS thread didn't finish"
    assert sess.error is None, sess.error


def test_pokemon_data(client):
    """Team builder dropdown data is complete and consistent"""
    data = client.get("/pokemon-data").json()
    for key in ("pokemon", "moves", "natures", "abilities", "items", "nameToId",
                "baseStats", "natureMultipliers"):
        assert data[key], key
    assert "Charmander" in data["pokemon"] and "Ember" in data["moves"]
    assert set(data["nameToId"]) <= set(data["pokemon"])
    assert data["baseStats"]["Charmander"]["HP"] == 39
    assert set(data["moveInfo"]) == set(data["moves"])
    assert "Struggle" not in data["moves"]
    assert data["moveInfo"]["Ember"] == {"type": "Fire", "category": "Special", "power": 40,
                                         "accuracy": 100, "pp": 25}
    assert set(data["pokemonTypes"]) == set(data["pokemon"])
    assert data["pokemonTypes"]["Charmander"] == ["Fire"]
    assert data["pokemonTypes"]["Bulbasaur"] == ["Grass", "Poison"]
    assert set(data["pokemonAbilities"]) == set(data["pokemon"])
    assert data["pokemonAbilities"]["Bulbasaur"] == ["Chlorophyll", "Overgrow"]
    assert set(a for abs_ in data["pokemonAbilities"].values() for a in abs_) <= set(data["abilities"])
    assert data["pokemonAbilities"]["Zubat"] == ["Inner Focus"]  # PkDB lists it twice
    assert all(len(set(abs_)) == len(abs_) for abs_ in data["pokemonAbilities"].values())
    assert set(data["learnsets"]) == set(data["pokemon"])
    assert data["learnsets"]["Bulbasaur"][:3] == [[1, "Tackle"], [1, "Growl"], [5, "Vine Whip"]]
    assert "Magnemite" in data["genderless"] and "Bulbasaur" not in data["genderless"]
    assert data["naturalGift"]["Oran Berry"] == {"type": "Poison", "power": 60}
    assert "Leftovers" not in data["naturalGift"]


def test_trainers(client):
    """Trainer list is TrainerDB.json as-is, plus what a trainer lacks"""
    data = client.get("/trainers").json()
    assert "Gym Leader Roark 1" in data
    assert all("team" in t for t in data.values())
    assert "lacks" not in data["Gym Leader Roark 1"]
    # Every trainer runs since 12.3, so no team lacks anything
    assert not any("lacks" in t for t in data.values())
    assert all(t["lacks"] for t in data.values() if "lacks" in t)


def test_box_round_trip(client, tmp_path):
    """POST /box then GET /box returns the same entries (temp file only)"""
    assert client.get("/box").json() == []
    entry = {**TEAM_MEMBER, "id": "abc"}
    entry.pop("item")
    assert client.post("/box", json=[entry]).json() == {"status": "saved"}
    got = client.get("/box").json()
    assert len(got) == 1 and got[0]["name"] == "Charmander" and got[0]["id"] == "abc"
    assert json.loads((tmp_path / "box.json").read_text(encoding="utf-8")) == got


def test_box_keeps_the_held_item(client):
    """A party's item edit reaches the box, an entry without one has none"""
    entry = {**TEAM_MEMBER, "id": "a"}
    plain = {**TEAM_MEMBER, "id": "b"}
    plain.pop("item")
    assert client.post("/box", json=[entry, plain]).json() == {"status": "saved"}
    got = {e["id"]: e["item"] for e in client.get("/box").json()}
    assert got == {"a": "Oran Berry", "b": None}


def test_build_battle_ignores_a_gender_on_a_genderless_species():
    """A box saved before PkDB knew it can still say Male: Rivalry and Attract must not see that"""
    def config(name):
        return main.PokemonConfig(name=name, gender="Male", ability="Sturdy", moves=["Tackle"])
    battle = main._build_battle(main.BattleConfig(  # pylint: disable=protected-access
        my_team=[config("Magnemite"), config("Geodude")], opp_team=[config("Geodude")],
    ))
    assert battle[Pok.GENDER] == Gender.GENDERLESS
    assert battle[POK_LEN + Pok.GENDER] == Gender.MALE


@pytest.mark.parametrize("name, item, ability, form, form_ability", [
    ("Giratina", "Griseous Orb", "Pressure", "Giratina_origin", "Levitate"),
    ("Giratina_origin", None, "Levitate", "Giratina", "Pressure"),
    ("Giratina", None, "Pressure", "Giratina", "Pressure"),
    ("Giratina_origin", "Griseous Orb", "Levitate", "Giratina_origin", "Levitate"),
])
def test_build_battle_sets_giratina_form_by_its_item(name, item, ability, form, form_ability):
    """[pp] BoxPokemon_SetGiratinaForm: Origin (Levitate) with a Griseous Orb, Altered (Pressure)
    without, whatever the box says"""
    mon = main.PokemonConfig(name=name, ability=ability, moves=["Tackle"], item=item)
    foe = main.PokemonConfig(name="Geodude", ability="Sturdy", moves=["Tackle"])
    battle = main._build_battle(main.BattleConfig(  # pylint: disable=protected-access
        my_team=[mon], opp_team=[foe],
    ))
    assert battle[Pok.ID] == getattr(PokemonName, form.upper())
    assert battle[Pok.AB_ID] == getattr(AbilityNames, form_ability.upper())


def test_build_battle_writes_my_worths():
    """A worth sent for a party member lands in its slot, None keeps the default, the foe stays 0"""
    mine = [main.PokemonConfig(name=n, ability="Sturdy", moves=["Tackle"], worth=w)
            for n, w in (("Geodude", 250), ("Onix", None), ("Graveler", 0))]
    foe = main.PokemonConfig(name="Geodude", ability="Sturdy", moves=["Tackle"], worth=300)
    battle = main._build_battle(main.BattleConfig(  # pylint: disable=protected-access
        my_team=mine, opp_team=[foe],
    ))
    assert [battle[i * POK_LEN + Pok.WORTH] for i in (0, 1, 2, 6)] == [250, DEFAULT_WORTH, 0, 0]


@pytest.mark.parametrize("worth", (-1, WORTH_CAP + 1))
def test_start_refuses_a_worth_out_of_range(client, worth):
    """A worth below 0 or above the cap is a validation error, not a search"""
    res = client.post("/start", json={"my_team": [{**TEAM_MEMBER, "worth": worth}],
                                      "opp_team": [OPP_MEMBER]})
    assert res.status_code == 422


def test_box_keeps_the_death_box(client):
    """The death box is the same file: dead round-trips, and an entry without it isn't dead"""
    alive = {**TEAM_MEMBER, "id": "a"}
    alive.pop("item")
    dead = {**alive, "id": "b", "dead": True}
    assert client.post("/box", json=[alive, dead]).json() == {"status": "saved"}
    got = {entry["id"]: entry["dead"] for entry in client.get("/box").json()}
    assert got == {"a": False, "b": True}


def test_box_empty_file_is_an_empty_box(client, tmp_path):
    """The committed box.json is 0 bytes: the app starts with an empty box"""
    (tmp_path / "box.json").write_text("", encoding="utf-8")
    assert client.get("/box").json() == []


def test_box_unreadable_file_is_an_error_not_an_empty_box(client, tmp_path):
    """An empty answer would let the next save wipe the file"""
    (tmp_path / "box.json").write_text('[{"name": "Starly"', encoding="utf-8")
    response = client.get("/box")
    assert response.status_code == 500 and "box.json" in response.json()["detail"]
    assert (tmp_path / "box.json").read_text(encoding="utf-8") == '[{"name": "Starly"'


def test_encounters(client):
    """Encounter data is EncounterDB.json as-is, in its order"""
    data = client.get("/encounters").json()
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DataBase", "EncounterDB.json")
    with open(path, encoding="utf-8") as f:
        db = json.load(f)
    assert data["starters"] == ["Turtwig", "Chimchar", "Piplup"]
    assert list(data["locations"]) == list(db["locations"])


def test_nuzlocke_without_a_file_is_an_empty_run(client):
    """A new run: no starter, no gender, every location open"""
    assert client.get("/nuzlocke").json() == {
        "player": "",
        "starter": {"species": "", "status": "caught"},
        "encounters": {},
        "last_trainer": "",
        "items": [],
        "bag": {},
    }


def test_item_locations(client):
    """Item data is ItemLocationDB.json as-is, in story order"""
    data = client.get("/item-locations").json()
    assert list(data["locations"])[0] == "Lake Verity"
    assert data["locations"]["Oreburgh City"][-1]["item"] == "TM76"


def test_nuzlocke_round_trip(client, tmp_path):
    """POST /nuzlocke then GET /nuzlocke returns the same run (temp file only)"""
    run = {
        "player": "Female",
        "starter": {"species": "Piplup", "status": "caught"},
        "encounters": {
            "Route 201": {"species": "Starly", "status": "dead"},
            "Route 202": {"species": "", "status": "missed"},
        },
        "last_trainer": "Lass Natalie 1",
        "items": ["Route 203||Silk Scarf|"],
        "bag": {"Oran Berry": 3},
    }
    assert client.post("/nuzlocke", json=run).json() == {"status": "saved"}
    assert client.get("/nuzlocke").json() == run
    assert json.loads((tmp_path / "nuzlocke.json").read_text(encoding="utf-8")) == run
    assert not (tmp_path / "nuzlocke.json.tmp").exists()


def test_nuzlocke_loads_a_run_saved_with_nicknames(client, tmp_path):
    """Runs saved before nicknames were removed still load, the nickname is just dropped"""
    old = {"player": "", "starter": {"species": "Piplup", "nickname": "Pip", "status": "caught"}, "encounters": {}}
    (tmp_path / "nuzlocke.json").write_text(json.dumps(old), encoding="utf-8")
    assert client.get("/nuzlocke").json()["starter"] == {"species": "Piplup", "status": "caught"}


def test_nuzlocke_loads_a_run_saved_before_last_trainer(client, tmp_path):
    """Runs saved before the last trainer was kept still load, with none picked"""
    old = {"player": "Male", "starter": {"species": "Piplup", "status": "caught"}, "encounters": {}}
    (tmp_path / "nuzlocke.json").write_text(json.dumps(old), encoding="utf-8")
    assert client.get("/nuzlocke").json() == {**old, "last_trainer": "", "items": [], "bag": {}}


def test_nuzlocke_run_saved_before_the_bag_gets_its_ticked_items(client, tmp_path):
    """One of each item pickup already ticked, a TM isn't a bag item. A saved bag is left alone."""
    old = {"player": "", "starter": {"species": "", "status": "caught"}, "encounters": {},
           "last_trainer": "", "items": ["Jubilife City||Scope Lens|", "Lake Verity||TM38|Item on ground"]}
    (tmp_path / "nuzlocke.json").write_text(json.dumps(old), encoding="utf-8")
    assert client.get("/nuzlocke").json()["bag"] == {"Scope Lens": 1}
    (tmp_path / "nuzlocke.json").write_text(json.dumps({**old, "bag": {}}), encoding="utf-8")
    assert client.get("/nuzlocke").json()["bag"] == {}


@pytest.mark.parametrize("text", ["", "{ not json", '{"player": "Nobody"}'])
def test_nuzlocke_unreadable_file_is_an_error_not_an_empty_run(client, tmp_path, text):
    """The tracker saves every change, so an empty answer would end up replacing the real run"""
    (tmp_path / "nuzlocke.json").write_text(text, encoding="utf-8")
    assert client.get("/nuzlocke").status_code == 500
    assert (tmp_path / "nuzlocke.json").read_text(encoding="utf-8") == text


def test_nuzlocke_rejects_an_unknown_status(client, tmp_path):
    """A bad save is refused and leaves the file alone"""
    bad = {"encounters": {"Route 201": {"species": "Starly", "status": "lost"}}}
    assert client.post("/nuzlocke", json=bad).status_code == 422
    assert not (tmp_path / "nuzlocke.json").exists()


def test_no_session_endpoints(client):
    """Endpoints that need a run answer cleanly without one"""
    assert client.get("/node_info/123").json() == {"error": "no active battle"}
    assert client.post("/stop").json() == {"status": "stopped"}


def test_start_rejects_bad_config(client):
    """Unknown species reports an error instead of crashing"""
    bad = {**TEAM_MEMBER, "name": "NotAPokemon"}
    res = client.post("/start", json={"my_team": [bad], "opp_team": [OPP_MEMBER],
                                      "iterations": 10}).json()
    assert res["status"] == "error"


def test_start_refuses_what_the_engine_lacks(client):
    """An opponent with a move the engine can't run is refused before the running search is touched"""
    foe = {**OPP_MEMBER, "moves": ["Tackle", "Twister"]}
    res = client.post("/start", json={"my_team": [TEAM_MEMBER], "opp_team": [foe], "iterations": 10}).json()
    assert res == {"status": "error", "error": "Not supported yet: Twister"}


def test_start_node_info_and_continue(client):
    """Full happy path: start a tiny search, inspect the root, continue from it"""
    res = client.post("/start", json={
        "my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER, OPP_MEMBER],
        "iterations": 60, "trainer_items": ["Potion"],
    }).json()
    assert res == {"status": "started"}
    sess = main._session  # pylint: disable=protected-access
    _wait(sess)
    assert sess.iterations == 60 and sess.root.visits == 60

    root_id = str(id(sess.root))
    info = client.get(f"/node_info/{root_id}").json()
    assert info["my_active"]["name"] == "Charmander"
    assert info["opp_active"]["name"] == "Squirtle"
    assert client.get("/node_info/does-not-exist").json() == {"error": "node not found"}

    res = client.post("/continue_from_node", json={
        "node_id": root_id, "iterations": 30, "my_active_hp": 5, "opp_active_hp": 7,
        "bench_hps": {},
    }).json()
    assert res == {"status": "started"}
    new_sess = main._session  # pylint: disable=protected-access
    assert new_sess is not sess
    _wait(new_sess)
    assert new_sess.root.snapshot.my_slice[Pok.CURRENT_HP] == 5


def test_search_without_a_cap_stops_when_memory_runs_low(client, monkeypatch):
    """The app sends no iterations: the search ends at the first check that finds the memory low"""
    monkeypatch.setattr(main, "CHECK_EVERY", 20)
    monkeypatch.setattr(main, "physical_memory", lambda: (1, 10))
    res = client.post("/start", json={"my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER, OPP_MEMBER]}).json()
    assert res == {"status": "started"}
    sess = main._session  # pylint: disable=protected-access
    _wait(sess)
    assert sess.max_iterations is None and sess.iterations == 21
    assert sess.stopped_by == "memory" and not sess.running


def test_memory_is_low_under_the_reserve(monkeypatch):
    """Under MEMORY_RESERVE of the machine's total, and never where the memory can't be read"""
    total = 1000
    reserve = int(main.MEMORY_RESERVE * total)
    monkeypatch.setattr(main, "physical_memory", lambda: (reserve - 1, total))
    assert main._memory_low()  # pylint: disable=protected-access
    monkeypatch.setattr(main, "physical_memory", lambda: (reserve, total))
    assert not main._memory_low()  # pylint: disable=protected-access
    monkeypatch.setattr(main, "physical_memory", lambda: None)
    assert not main._memory_low()  # pylint: disable=protected-access


@pytest.mark.skipif(sys.platform != "win32", reason="read from Windows")
def test_physical_memory_reads_the_machine():
    """(free, total) in bytes"""
    free, total = physical_memory()
    assert 0 < free <= total


def _pack(*turns):
    """step_arr's answer for these (foe's party slot, what it did, PP paid), oldest first"""
    did = 0
    for foe, what, paid in turns:
        did = did << OPP_TURN_BITS | ((foe << 5 | what << 2 | paid) + 1)
    return did


TACKLE = _pack((0, 1, 1))
TAIL_WHIP = _pack((0, 2, 1))


def _merged_node(client):
    """A finished tiny search and one of its outcome nodes, made to look like Tackle and Tail Whip
    merged into it, its snapshot coming from a visit that used Tackle"""
    client.post("/start", json={
        "my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER], "iterations": 60,
    })
    sess = main._session  # pylint: disable=protected-access
    _wait(sess)
    node = next(iter(sess.root.children.values()))[0]
    node.opp_moves = {TACKLE: 3, TAIL_WHIP: 1}
    node.snapshot.opp_move_idx = TACKLE
    return sess, node


def _foe_pp(battle):
    foe = pok_slice(battle, 0, True)
    return [int(move_slice(foe, m)[Move.PP]) for m in (0, 1)]


def _continue_foe_pp(client, sess, node, **extra):
    """Foe's PP in the search that starts from the node"""
    res = client.post("/continue_from_node", json={
        "node_id": str(id(node)), "iterations": 5, "my_active_hp": 5, "opp_active_hp": 7,
        "bench_hps": {}, **extra,
    }).json()
    assert res == {"status": "started"}
    new_sess = main._session  # pylint: disable=protected-access
    assert new_sess is not sess
    _wait(new_sess)
    return _foe_pp(new_sess.battle_array)


def test_continue_charges_the_move_picked_on_the_path(client):
    """The root's PP minus the move the path says, not the visit that made the node"""
    sess, node = _merged_node(client)
    tackle, tail_whip = _foe_pp(sess.battle_array)
    path = [{"node_id": str(id(node)), "opp_move": "Tail Whip"}]
    assert _continue_foe_pp(client, sess, node, path=path) == [tackle, tail_whip - 1]


def test_continue_with_a_label_it_doesnt_know_takes_the_most_seen_move(client):
    """A step always has a move when the node saw one"""
    sess, node = _merged_node(client)
    tackle, tail_whip = _foe_pp(sess.battle_array)
    path = [{"node_id": str(id(node)), "opp_move": "Nope"}]
    assert _continue_foe_pp(client, sess, node, path=path) == [tackle - 1, tail_whip]


@pytest.mark.parametrize("stale_path", [False, True])
def test_continue_without_the_path_is_the_snapshot(client, stale_path):
    """No clicks to go by, or a node that isn't where they say"""
    sess, node = _merged_node(client)
    expected = _foe_pp(reconstruct_battle_array(node.snapshot, sess.battle_array))
    extra = {"path": [{"node_id": "gone", "opp_move": "Tackle"}]} if stale_path else {}
    assert _continue_foe_pp(client, sess, node, **extra) == expected


def test_continue_without_hp_starts_from_the_nodes(client):
    """A click on an outcome sends no HP"""
    sess, node = _merged_node(client)
    hp = [i * POK_LEN + Pok.CURRENT_HP for i in range(12)]
    expected = reconstruct_battle_array(node.snapshot, sess.battle_array)[hp]
    res = client.post("/continue_from_node", json={"node_id": str(id(node)), "iterations": 5}).json()
    assert res == {"status": "started"}
    new_sess = main._session  # pylint: disable=protected-access
    assert new_sess is not sess
    _wait(new_sess)
    assert (new_sess.battle_array[hp] == expected).all()


def test_a_new_search_drops_the_old_tree(client):
    """Its memory is free before the new search first checks what's left"""
    sess, node = _merged_node(client)
    assert sess.root.children
    _continue_foe_pp(client, sess, node)
    assert not sess.root.children


@pytest.mark.parametrize("did, label", [
    (_pack((0, OPP_DIDNT_MOVE, 0)), "Didn't move"),
    (_pack((0, 2, 1)), "Tail Whip"),
    (_pack((0, OPP_STRUGGLED, 0)), "Struggle"),
    (_pack((0, OPP_SWITCHED, 0)), "Switched"),
    (_pack((0, OPP_USED_ITEM, 0)), "Used item"),
    (_pack((0, 1, 1), (0, 2, 0)), "Tackle, then Tail Whip"),
    (_pack((0, 1, 1), (0, OPP_DIDNT_MOVE, 0)), "Tackle, then didn't move"),
    (_pack((0, OPP_DIDNT_MOVE, 0), (1, 1, 1)), "Didn't move, then Bulbasaur: Tackle"),
])
def test_opp_move_label(did, label):
    """Named from the foe that moved in that turn, also when another one is in by the end"""
    battle = main._build_battle(main.BattleConfig(  # pylint: disable=protected-access
        my_team=[TEAM_MEMBER],
        opp_team=[OPP_MEMBER, {**OPP_MEMBER, "name": "Bulbasaur", "ability": "Overgrow"}],
    ))
    assert opp_move_label(did, battle) == label


def _tree_with(counts_per_child):
    """The serialized root of a tree whose only action has these outcomes, (opp_moves, win_chance)"""
    battle = main._build_battle(main.BattleConfig(  # pylint: disable=protected-access
        my_team=[TEAM_MEMBER], opp_team=[OPP_MEMBER]
    ))
    state = GameState(battle)
    root = Node(state)
    children = []
    for counts, win in counts_per_child:
        child = Node(state.clone().step((1, 0)))
        child.opp_moves = counts
        child.win_chance = win
        child.visits = sum(counts.values())
        children.append(child)
    root.children[(1, 0)] = children
    tree = serialize_node(root, battle)
    json.dumps(tree)
    return tree


def test_outcome_rows_add_up_what_the_foe_did_over_the_outcomes():
    """A move on two outcomes is one row, with its visits and the win chance weighted by them, most
    often first. Every node also says how often each row got to it"""
    tree = _tree_with([({TACKLE: 6, TAIL_WHIP: 2}, 0.5), ({TACKLE: 2}, 1.0)])
    assert tree["opp_moves"] == {}
    action = tree["actions"]["1_0"]
    assert action["opp_moves"] == [
        {"label": "Tackle", "visits": 8, "win_chance": 0.625},
        {"label": "Tail Whip", "visits": 2, "win_chance": 0.5},
    ]
    assert [n["opp_moves"] for n in action["nodes"]] == [{"Tackle": 6, "Tail Whip": 2}, {"Tackle": 2}]


def test_outcome_rows_keep_two_equal_moves_in_place():
    """First seen first, so they don't swap on every update"""
    rows = _tree_with([({TAIL_WHIP: 2, TACKLE: 2}, 0.5)])["actions"]["1_0"]["opp_moves"]
    assert [r["label"] for r in rows] == ["Tail Whip", "Tackle"]


def test_outcome_rows_join_the_same_move_paying_different_pp():
    """Locked in some visits and not in others: it's still one thing the foe did"""
    rows = _tree_with([({TACKLE: 2, _pack((0, 1, 0)): 3}, 0.5)])["actions"]["1_0"]["opp_moves"]
    assert rows == [{"label": "Tackle", "visits": 5, "win_chance": 0.5}]


def test_no_outcome_rows_without_a_foe_turn():
    """I only picked a replacement"""
    assert _tree_with([({}, 0.5)])["actions"]["1_0"]["opp_moves"] == []


def test_max_pp_covers_every_move():
    """Every MoveDB move has its base PP, hyphenated names (Mud-Slap, Will-O-Wisp) included"""
    from backend.serializer import _MOVE_ID_TO_MAX_PP  # pylint: disable=import-outside-toplevel
    from DataBase.MoveDB import MoveName  # pylint: disable=import-outside-toplevel
    from DataBase.loader import moveDB  # pylint: disable=import-outside-toplevel
    missing = [k for k, e in moveDB.items()
               if _MOVE_ID_TO_MAX_PP.get(getattr(MoveName, e["name"].upper())) != e["pp"]]
    assert not missing, missing
    assert _MOVE_ID_TO_MAX_PP[MoveName.MUD_SLAP] == 10
    assert _MOVE_ID_TO_MAX_PP[MoveName.WILL_O_WISP] == 15


def test_serialize_node_is_json_ready():
    """The tree payload sent over the websocket survives json.dumps and has the fields
    frontend/src/types.ts expects"""
    root_state = GameState(build_scenario("starters"))
    root = Node(root_state)
    mcts_loop(root, root_state, max_iterations=200, terminal_iterations=10**9)
    tree = serialize_node(root, root_state.battle_array, min_visits=1, max_depth=3)
    json.dumps(tree)
    for key in ("id", "visits", "wins", "win_chance", "dead_avg", "snapshot", "actions"):
        assert key in tree
    snap = tree["snapshot"]
    for key in ("phase", "my", "opp", "my_bench", "opp_bench", "trainer_items", "turn"):
        assert key in snap
    assert snap["my"]["name"] == "Charmander"
    assert snap["my"]["types"] == ["Fire"] and snap["my"]["level"] > 0
    for bench in snap["my_bench"] + snap["opp_bench"]:
        assert bench["types"], bench["name"]
    for mv in snap["my"]["moves"]:
        for key in ("name", "pp", "max_pp", "type", "category", "power"):
            assert key in mv
        assert mv["type"] and mv["category"] in ("Physical", "Special", "Status")
    assert tree["actions"], "root should list its explored actions"
    for act in tree["actions"].values():
        for key in ("action_type", "action_idx", "label", "total_visits", "win_chance",
                    "nodes", "move_type", "category", "power"):
            assert key in act
        assert 0.0 <= act["win_chance"] <= 1.0
        if act["action_type"] == 1 and act["label"] != "Struggle":
            assert act["move_type"] and act["category"], act["label"]
        else:
            assert act["move_type"] is None, act["label"]
    ember = [a for a in tree["actions"].values() if a["label"] == "Ember"]
    if ember:
        assert (ember[0]["move_type"], ember[0]["category"], ember[0]["power"]) == (
            "Fire", "Special", 40)


def test_snapshot_has_ability_and_gender():
    """The battle view's hover cards read these: a changed ability shows, genderless is None"""
    battle = build_scenario("starters")
    battle[Pok.GENDER] = Gender.FEMALE
    battle[Pok.AB_ID] = AbilityNames.ROCK_HEAD
    opp_first = 6 * POK_LEN
    battle[opp_first + Pok.GENDER] = Gender.GENDERLESS
    root_state = GameState(battle)
    root = Node(root_state)
    mcts_loop(root, root_state, max_iterations=20, terminal_iterations=10**9)
    snap = serialize_node(root, root_state.battle_array, min_visits=1, max_depth=1)["snapshot"]
    json.dumps(snap)
    assert snap["my"]["gender"] == "Female"
    assert snap["my"]["ability"] == "Rock Head"
    assert snap["opp"]["gender"] is None
    assert snap["opp"]["ability"]
    for bench in snap["my_bench"] + snap["opp_bench"]:
        assert bench["ability"], bench["name"]
        assert "gender" in bench


def test_warm_up_runs_a_throwaway_search(monkeypatch, capsys):
    """The startup warm-up builds its battle and searches without touching the real session"""
    monkeypatch.setattr(main, "_session", None)
    monkeypatch.setattr(main, "_WARMUP_CONFIG",
                        main._WARMUP_CONFIG.model_copy(update={"iterations": 20}))  # pylint: disable=protected-access
    main._warm_up()  # pylint: disable=protected-access
    assert "engine ready" in capsys.readouterr().out
    assert main._session is None and not main._warmup_running  # pylint: disable=protected-access


def test_warm_up_searches_with_the_network_then_rollouts(monkeypatch):
    """The network's path for the searches, rollouts for worth's (and for searches without the network)"""
    nets = []
    monkeypatch.setattr(main, "_mcts_worker", lambda session, state: nets.append(session.net))
    main._warm_up()  # pylint: disable=protected-access
    assert isinstance(nets[0], main.Net) and nets[1:] == [None]
    nets.clear()
    monkeypatch.setattr(main, "_app_net", lambda: None)
    main._warm_up()  # pylint: disable=protected-access
    assert nets == [None]


def test_the_shipped_network_loads():
    """NeuralNetwork/data/<APP_MODEL>.npz fits this code's battle layout and encoder, and has a policy head.
    After a change to either the app searches with rollouts until a model trained on the new layout ships"""
    w, dims, policy = main._load_net(main.APP_WEIGHTS)  # pylint: disable=protected-access
    assert w.dtype == np.float32 and len(dims) == 8
    assert policy is not None and policy[0].dtype == np.float32


def _visits(root):
    """Visits per action at the root"""
    return {action: sum(c.visits for c in kids) for action, kids in root.children.items()}


def _walk(node):
    yield node
    for kids in node.children.values():
        for kid in kids:
            yield from _walk(kid)


def _worker_root(net, iterations=60, seed=5):
    """The tree of an app search with net, started as _launch starts it"""
    state = GameState(build_scenario("starters"))
    session = main.Session(Node(state), state.battle_array.copy(), iterations)
    session.seed, session.net = seed, net
    main._mcts_worker(session, state)  # pylint: disable=protected-access
    assert session.error is None and session.root.visits == iterations
    return session.root


def test_the_app_search_uses_the_policy(monkeypatch):
    """With a policy head the app's search is PUCT at APP_PUCT_C with APP_PRIOR_EVEN, as Gate 4 played it: the
    same seeded tree as the arena's settings give. The root has no priors, every other live node has them"""
    net = main._search_net()  # pylint: disable=protected-access
    root = _worker_root(net)
    nodes = [n for n in _walk(root) if n is not root]
    live = [n for n in nodes if not n.snapshot.terminal]
    assert root.priors is None and live
    assert all(n.priors is not None and abs(float(n.priors.sum()) - 1.0) < 1e-5 for n in live)
    assert all(n.priors is None for n in nodes if n.snapshot.terminal)

    monkeypatch.setattr("SearchEngine.my_mcts.PUCT_C", main.APP_PUCT_C)
    monkeypatch.setattr("SearchEngine.my_mcts.PRIOR_EVEN", main.APP_PRIOR_EVEN)
    main._seed_all(5)  # pylint: disable=protected-access
    state = GameState(build_scenario("starters"))
    same = Node(state)
    mcts_loop(same, state, max_iterations=60, terminal_iterations=10**9, net=net)
    assert _visits(same) == _visits(root) and same.total_value == root.total_value


def test_only_the_app_search_uses_the_policy():
    """The settings stay with the app's search: the globals are off, so a rollout search (worth's, or the
    app's without the network) and a network without a head give the trees they gave before, with no priors"""
    from SearchEngine import my_mcts  # pylint: disable=import-outside-toplevel
    net = main._search_net()  # pylint: disable=protected-access
    headless = main.Net(net.w, net.dims)
    for searcher in (None, headless):
        _worker_root(net)
        root = _worker_root(searcher)
        assert my_mcts.PUCT_C == 0.0 and my_mcts.PRIOR_EVEN == 1.0
        main._seed_all(5)  # pylint: disable=protected-access
        state = GameState(build_scenario("starters"))
        same = Node(state)
        mcts_loop(same, state, max_iterations=60, terminal_iterations=10**9, net=searcher)
        assert _visits(same) == _visits(root) and same.total_value == root.total_value
        assert all(n.priors is None for n in _walk(root))


def test_settled_shows_only_for_the_policy(client, monkeypatch):
    """The search's checks keep session.settled, which the websocket sends. The search doesn't stop for it, and
    without the policy it's never read: the rule was measured with it"""
    class Pick:
        """A pick that settles at its second check and not at its third"""
        def __init__(self, check_every):
            assert check_every == 5
            self.answers = [False, True, False]

        def check(self, root):
            """The next answer, after as many visits"""
            seen.append(root.visits)
            return self.answers.pop(0)

    seen = []
    loaded = main._load_net(main.APP_WEIGHTS)  # pylint: disable=protected-access
    monkeypatch.setattr(main, "_app_net", lambda: loaded)
    net = main._search_net()  # pylint: disable=protected-access
    monkeypatch.setattr(main, "CHECK_EVERY", 5)
    monkeypatch.setattr(main, "_memory_low", lambda: False)
    monkeypatch.setattr(main, "SettledPick", Pick)
    monkeypatch.setattr(main, "serialize_node", lambda *_: {})  # JIT off: a network leaf's float32 isn't JSON
    for searcher, iterations, settled, checks in ((net, 12, True, [6, 11]), (net, 17, False, [6, 11, 16]),
                                                  (main.Net(net.w, net.dims), 12, False, []), (None, 12, False, [])):
        seen.clear()
        state = GameState(build_scenario("starters"))
        session = main.Session(Node(state), state.battle_array.copy(), iterations)
        session.net = searcher
        main._mcts_worker(session, state)  # pylint: disable=protected-access
        assert session.error is None and session.iterations == iterations
        assert session.settled is settled and seen == checks
        monkeypatch.setattr(main, "_session", session)
        with client.websocket_connect("/ws") as ws:  # the tree first, then only the status
            assert [ws.receive_json()["settled"] for _ in range(2)] == [settled] * 2


def test_a_model_without_a_head_still_loads(tmp_path, capsys, monkeypatch):
    """Its values are used and the log says it has no policy head"""
    from NeuralNetwork import weights  # pylint: disable=import-outside-toplevel
    path = str(tmp_path / "plain.npz")
    weights.save(path, weights.random_model(seed=1))
    loaded = main._load_net(path)  # pylint: disable=protected-access
    assert loaded[2] is None and "no policy head" in capsys.readouterr().out
    monkeypatch.setattr(main, "_app_net", lambda: loaded)
    net = main._search_net()  # pylint: disable=protected-access
    assert net.policy is None and _worker_root(net, 10).visits == 10


@pytest.mark.parametrize("bad", ["missing", "not an npz", "another layout"])
def test_weights_that_dont_load_leave_rollouts(tmp_path, capsys, bad):
    """A missing, broken or mismatched file is None, with the reason in the log"""
    from NeuralNetwork import weights  # pylint: disable=import-outside-toplevel
    path = tmp_path / "model.npz"
    if bad == "not an npz":
        path.write_bytes(b"not an npz")
    elif bad == "another layout":
        model = weights.random_model()
        model.meta["layout_hash"] = "another"
        weights.save(str(path), model)
    assert main._load_net(str(path)) is None  # pylint: disable=protected-access
    assert "not loaded, the search uses rollouts" in capsys.readouterr().out


def test_searches_use_the_network_each_with_its_own_buffers(client, monkeypatch, tmp_path):
    """Start and Continue search with the app's network, a Net per search sharing its weights, the record
    names it and the replay repeats the search. Without the network a search records none"""
    from backend.replay_search import load, load_network, replay  # pylint: disable=import-outside-toplevel
    loaded = main._load_net(main.APP_WEIGHTS)  # pylint: disable=protected-access
    monkeypatch.setattr(main, "_app_net", lambda: loaded)
    record = str(tmp_path / "logs" / main.LAST_SEARCH)
    client.post("/start", json={"my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER], "iterations": 8})
    sess = main._session  # pylint: disable=protected-access
    _wait(sess)
    assert sess.net.w is loaded[0] and sess.root.visits == 8
    assert load_network(record) == main.APP_MODEL

    def visits(root):
        return {str(action): sum(c.visits for c in children) for action, children in root.children.items()}

    battle, seed, iterations = load(record)
    net = main._search_net()  # pylint: disable=protected-access
    assert visits(replay(battle, seed, iterations, net).root) == visits(sess.root)

    client.post("/continue_from_node", json={"node_id": str(id(sess.root)), "iterations": 4})
    new = main._session  # pylint: disable=protected-access
    _wait(new)
    assert new.net.w is loaded[0] and new.net.buffers[3] is not sess.net.buffers[3]

    monkeypatch.setattr(main, "_app_net", lambda: None)
    client.post("/start", json={"my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER], "iterations": 4})
    _wait(main._session)  # pylint: disable=protected-access
    assert main._session.net is None and load_network(record) == ""  # pylint: disable=protected-access


def test_no_warm_up_with_jit_off(client):
    """pytest runs with NUMBA_DISABLE_JIT=1, so the lifespan never starts the warm-up thread"""
    assert client.get("/box").status_code == 200
    assert not main._warmup_running  # pylint: disable=protected-access


def test_cache_dir_is_keyed_by_sources(tmp_path):
    """A source edit gets a new cache folder and the old one is deleted"""
    from Utils.jit_cache import cache_dir  # pylint: disable=import-outside-toplevel
    (tmp_path / "Engine").mkdir()
    src = tmp_path / "Engine" / "a.py"
    src.write_text("x = 1")
    first = cache_dir("backend", ("Engine",), str(tmp_path))
    os.makedirs(first)
    assert cache_dir("backend", ("Engine",), str(tmp_path)) == first
    src.write_text("x = 2")
    second = cache_dir("backend", ("Engine",), str(tmp_path))
    assert second != first and not os.path.exists(first)


def test_cache_root_moves_the_cache(tmp_path):
    """PBO_CACHE_ROOT's folder replaces the repo's .numba_cache (the Electron app)"""
    from Utils.jit_cache import cache_dir  # pylint: disable=import-outside-toplevel
    (tmp_path / "src" / "Engine").mkdir(parents=True)
    (tmp_path / "src" / "Engine" / "a.py").write_text("x = 1")
    path = cache_dir("backend", ("Engine",), str(tmp_path / "src"), cache_root=str(tmp_path / "cache"))
    assert os.path.dirname(path) == str(tmp_path / "cache" / "backend")


def test_box_path_env(monkeypatch, tmp_path):
    """PBO_BOX_PATH overrides UserData/box.json"""
    monkeypatch.setenv("PBO_BOX_PATH", str(tmp_path / "box.json"))
    assert main._box_path() == str(tmp_path / "box.json")  # pylint: disable=protected-access
    monkeypatch.delenv("PBO_BOX_PATH")
    assert main._box_path().endswith(os.path.join("UserData", "box.json"))  # pylint: disable=protected-access


def test_nuzlocke_path_env(monkeypatch, tmp_path):
    """PBO_NUZLOCKE_PATH overrides UserData/nuzlocke.json"""
    monkeypatch.setenv("PBO_NUZLOCKE_PATH", str(tmp_path / "nuzlocke.json"))
    assert main._nuzlocke_path() == str(tmp_path / "nuzlocke.json")  # pylint: disable=protected-access
    monkeypatch.delenv("PBO_NUZLOCKE_PATH")
    assert main._nuzlocke_path().endswith(os.path.join("UserData", "nuzlocke.json"))  # pylint: disable=protected-access


def test_search_seed_env(monkeypatch):
    """PBO_SEED (dev.bat) makes searches repeat; without it (the installed app) they don't"""
    def draws():
        main._seed_search()  # pylint: disable=protected-access
        return [main.random.random() for _ in range(3)]

    monkeypatch.setenv("PBO_SEED", "37")
    assert draws() == draws()
    monkeypatch.delenv("PBO_SEED")
    main.random.seed(1)
    assert draws() != draws()


def test_log_dir_env(monkeypatch, tmp_path):
    """PBO_LOG_DIR overrides logs/ (the Electron app's logs folder)"""
    monkeypatch.setenv("PBO_LOG_DIR", str(tmp_path))
    assert main._log_dir() == str(tmp_path)  # pylint: disable=protected-access
    monkeypatch.delenv("PBO_LOG_DIR")
    assert main._log_dir() == os.path.join(main._ROOT, "logs")  # pylint: disable=protected-access


def test_health(client):
    """/health answers while the event loop runs"""
    assert client.get("/health").json() == {"status": "ok"}


def test_search_is_recorded_and_replays(client, tmp_path):
    """A search saves its start and seed, and the replay of that record runs the same search"""
    from backend.replay_search import load, replay  # pylint: disable=import-outside-toplevel
    config = {"my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER], "iterations": 200}
    assert client.post("/start", json=config).json()["status"] == "started"
    sess = main._session  # pylint: disable=protected-access
    _wait(sess)
    battle, seed, iterations = load(str(tmp_path / "logs" / main.LAST_SEARCH))
    assert np.array_equal(battle, sess.battle_array) and seed == sess.seed and iterations == 200

    def visits(root):
        return {str(action): sum(c.visits for c in children) for action, children in root.children.items()}

    again = replay(battle, seed, iterations)
    assert again.iterations == sess.iterations and visits(again.root) == visits(sess.root)


def test_backend_start_keeps_the_last_search(monkeypatch, tmp_path):
    """A new backend moves the last backend's last search to PREV_SEARCH"""
    monkeypatch.setattr(main, "_LOG_DIR", str(tmp_path))
    (tmp_path / main.LAST_SEARCH).write_bytes(b"hung")
    main._keep_prev_search()  # pylint: disable=protected-access
    assert (tmp_path / main.PREV_SEARCH).read_bytes() == b"hung"
    assert not (tmp_path / main.LAST_SEARCH).exists()


def test_exit_when_parent_closes(monkeypatch):
    """The backend exits once Electron's stdin pipe closes"""
    exits = []
    monkeypatch.setattr(main.os, "_exit", exits.append)
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"still open")
    os.close(write_fd)
    main._exit_when_parent_closes(read_fd)  # pylint: disable=protected-access
    os.close(read_fd)
    assert exits == [0]


def test_build_battle_friendship():
    """Mine default to 255, a trainer's to its species' base friendship, a given value wins"""
    def config(name, friendship=None):
        return main.PokemonConfig(name=name, ability="Cute Charm", moves=["Return"], friendship=friendship)
    battle = main._build_battle(main.BattleConfig(  # pylint: disable=protected-access
        my_team=[config("Lopunny"), config("Lopunny", 10)], opp_team=[config("Lopunny")],
    ))
    assert battle[Pok.FRIENDSHIP] == 255
    assert battle[POK_LEN + Pok.FRIENDSHIP] == 10
    assert battle[6 * POK_LEN + Pok.FRIENDSHIP] == 140


def test_box_entry_friendship_defaults_to_255():
    entry = main.BoxEntry(id="a", name="Lopunny")
    assert entry.friendship == 255


def test_build_battle_exp():
    """A given exp reaches the battle (kept inside its level), none is -1: it doesn't level up"""
    def config(exp=None):
        return main.PokemonConfig(name="Lopunny", level=30, ability="Cute Charm", moves=["Return"], exp=exp)
    battle = main._build_battle(main.BattleConfig(  # pylint: disable=protected-access
        my_team=[config(27500), config(), config(10 ** 6)], opp_team=[config(27500)],
    ))
    assert battle[Pok.EXP] == 27500
    assert battle[POK_LEN + Pok.EXP] == -1
    assert battle[2 * POK_LEN + Pok.EXP] == main.EXP_TABLE[0, 31] - 1  # Lopunny grows medium fast
    assert battle[6 * POK_LEN + Pok.EXP] == 27500 and main.BoxEntry(id="a", name="Lopunny").exp is None


def test_pokemon_data_exp_tables(client):
    """The box popup's "To next Lv." needs each species' growth and the tables"""
    data = client.get("/pokemon-data").json()
    assert set(data["growth"]) == set(data["pokemon"])
    assert data["expTable"][data["growth"]["Bulbasaur"]][100] == 1059860


@pytest.mark.parametrize("m_type, sprite", [
    (Types.NORMAL, PokemonName.CASTFORM), (Types.FIRE, 10013), (Types.WATER, 10014), (Types.ICE, 10015),
])
def test_castform_sprite_follows_its_form(make_pokemon, m_type, sprite):
    """The battle view shows Castform's sunny, rainy or snowy form for the type Forecast gave it"""
    arr = make_pokemon("Castform", 30, "Forecast", ["Weather Ball"]).to_np()
    arr[Pok.TYPE1] = m_type
    assert battle_sprite(arr) == sprite
    assert battle_sprite(make_pokemon("Charmander", 30, "Blaze", ["Ember"]).to_np()) == PokemonName.CHARMANDER


def test_field_shows_trick_room_and_tailwind():
    """The battle view gets Trick Room's turns left and Tailwind among a side's timed conditions"""
    from backend.serializer import _field  # pylint: disable=import-outside-toplevel
    from Models.helper import SideCondition  # pylint: disable=import-outside-toplevel
    from Models.idx_const import Field  # pylint: disable=import-outside-toplevel
    arr = build_scenario("starters")
    arr[Field.TRICKROOM] = 4
    arr[Field.OPP_SIDE_COND] |= SideCondition.TAILWIND
    arr[Field.OPP_TAILWIND_TURNS] = 2
    field = _field(arr[Field.MY_POK:])
    assert field["trick_room_turns"] == 4
    assert {"name": "Tailwind", "turns": 2} in field["opp_side"]
    assert not field["my_side"]


def test_field_shows_spikes_layers():
    """Spikes carry their layers, like Toxic Spikes"""
    from backend.serializer import _field  # pylint: disable=import-outside-toplevel
    from Models.helper import SideCondition  # pylint: disable=import-outside-toplevel
    from Models.idx_const import Field  # pylint: disable=import-outside-toplevel
    arr = build_scenario("starters")
    arr[Field.MY_SIDE_COND] |= SideCondition.SPIKES
    arr[Field.MY_SPIKES] = 3
    field = _field(arr[Field.MY_POK:])
    assert {"name": "Spikes", "layers": 3} in field["my_side"]



def test_field_shows_wish_future_sight_and_stockpile():
    """Wish and Future Sight / Doom Desire show with their turns left, named by the move, and the
    stockpile count as a chip"""
    from backend.serializer import _field, _pok  # pylint: disable=import-outside-toplevel
    from Models.helper import SideCondition  # pylint: disable=import-outside-toplevel
    from Models.idx_const import Field, Pok, POK_LEN  # pylint: disable=import-outside-toplevel
    from DataBase.MoveDB import MoveName  # pylint: disable=import-outside-toplevel
    arr = build_scenario("starters")
    arr[Field.MY_SIDE_COND] |= SideCondition.WISH
    arr[Field.MY_WISH_TURNS] = 1
    arr[Field.OPP_SIDE_COND] |= SideCondition.FUTURE_SIGHT
    arr[Field.OPP_FUTURE_TURNS] = 2
    arr[Field.OPP_FUTURE_MOVE] = MoveName.DOOM_DESIRE
    field = _field(arr[Field.MY_POK:])
    assert {"name": "Wish", "turns": 1} in field["my_side"]
    assert {"name": "Doom Desire", "turns": 2} in field["opp_side"]
    mine = arr[0:POK_LEN]
    mine[Pok.STOCKPILE] = 2 + 4 * 2
    assert "Stockpile 2" in _pok(mine)["vol_status"]


def test_a_transformed_pokemon_keeps_its_own_name(make_pokemon, make_battle):
    """The sprite is the species it turned into, the name stays its own"""
    arr = make_battle([make_pokemon("Ditto", 30, "Limber", ["Transform"])],
                      [make_pokemon("Geodude", 30, "Sturdy", ["Splash"])])
    turn_sim(0, (ActionType.MOVE, 0), arr)
    mine, foe = arr[0:POK_LEN], arr[6 * POK_LEN:7 * POK_LEN]
    assert mine[Pok.ID] == PokemonName.GEODUDE and own_species(mine) == PokemonName.DITTO
    assert battle_sprite(mine) == battle_sprite(foe)
    assert own_species(foe) == PokemonName.GEODUDE


def _view(arr):
    """The battle view's snapshot of a battle array"""
    from backend.serializer import _snapshot  # pylint: disable=import-outside-toplevel
    from SearchEngine.models import NodeSnapshot  # pylint: disable=import-outside-toplevel
    return _snapshot(NodeSnapshot.from_state(GameState(arr)), arr)


def test_substitute_trap_and_lock_chips(make_pokemon, make_battle):
    """A Substitute shows its HP, Mean Look / Block / Spider Web share one neutral chip, and a rampage,
    Rollout or a called lock names the move the Pokemon is kept on"""
    from Models.helper import VolStatus2  # pylint: disable=import-outside-toplevel
    from DataBase.MoveDB import MoveName  # pylint: disable=import-outside-toplevel
    arr = make_battle([make_pokemon("Geodude", 30, "Sturdy", ["Splash", "Rollout"])],
                      [make_pokemon("Tauros", 30, "Intimidate", ["Splash", "Thrash", "Metronome"])])
    mine, foe = arr[0:POK_LEN], arr[6 * POK_LEN:7 * POK_LEN]
    assert not _view(arr)["my"]["vol_status"] and not _view(arr)["opp"]["vol_status"]
    mine[Pok.VOL_STATUS2] |= VolStatus2.SUBSTITUTE | VolStatus2.MEAN_LOOK
    mine[Pok.SUB_HP] = 17
    mine[Pok.LOCKED_MOVE] = 1
    foe[Pok.LOCKED_MOVE] = 1
    snap = _view(arr)
    assert snap["my"]["vol_status"] == ["Can't Escape", "Substitute 17 HP", "Locked: Rollout"]
    assert snap["opp"]["vol_status"] == ["Locked: Thrash"]
    foe[Pok.LOCKED_MOVE] = 2
    foe[Pok.CALLED_MOVE] = MoveName.OUTRAGE
    assert _view(arr)["opp"]["vol_status"] == ["Locked: Outrage"]


def test_ability_the_ai_knows(make_pokemon, make_battle):
    """Mine is marked once a message named it or the foe's move gave it, the foe's never is"""
    from Models.helper import Enemy_AI_Knows  # pylint: disable=import-outside-toplevel
    from Models.idx_const import Field  # pylint: disable=import-outside-toplevel
    arr = make_battle([make_pokemon("Geodude", 30, "Sturdy", ["Splash"])],
                      [make_pokemon("Geodude", 30, "Sturdy", ["Splash"])])
    assert _view(arr)["my"]["ability_known"] is False
    arr[Pok.AB_KNOWN] = 1
    assert _view(arr)["my"]["ability_known"] is True
    arr[Pok.AB_KNOWN] = 0
    arr[Field.AI_KNOWS] = Enemy_AI_Knows.ABILITY
    snap = _view(arr)
    assert snap["my"]["ability_known"] is True
    assert "ability_known" not in snap["opp"]


def test_weather_ball_natural_gift_and_cloud_nine(make_pokemon, make_battle):
    """Weather Ball shows the weather's type and double power, Natural Gift the held berry's type and
    power, and a living Cloud Nine marks the weather as suppressed and leaves Weather Ball as it is"""
    from Models.helper import Weather  # pylint: disable=import-outside-toplevel
    from Models.idx_const import Field  # pylint: disable=import-outside-toplevel
    arr = make_battle(
        [make_pokemon("Castform", 30, "Forecast", ["Weather Ball", "Natural Gift"], item="Oran Berry"),
         make_pokemon("Geodude", 30, "Sturdy", ["Weather Ball", "Natural Gift"])],
        [make_pokemon("Golduck", 30, "Cloud Nine", ["Splash"]),
         make_pokemon("Geodude", 30, "Sturdy", ["Splash"])],
    )
    arr[Field.WEATHER] = Weather.RAIN
    def moves(entry):
        return [(m["type"], m["power"]) for m in entry["moves"]]
    snap = _view(arr)
    assert snap["field"]["weather"] == "Rain" and snap["field"]["weather_suppressed"] is True
    assert moves(snap["my"]) == [("Normal", 50), ("Poison", 60)]
    arr[6 * POK_LEN + Pok.AB_ID] = AbilityNames.DAMP
    snap = _view(arr)
    assert snap["field"]["weather_suppressed"] is False
    assert moves(snap["my"]) == [("Water", 100), ("Poison", 60)]
    assert moves(snap["my_bench"][0]) == [("Water", 100), ("Normal", 0)]


def _spite_node(client, my_moves=("Spite", "Scratch", "", "")):
    """A finished tiny search and the outcome node of my first move, made to look like the foe used
    Tackle there"""
    client.post("/start", json={
        "my_team": [{**TEAM_MEMBER, "moves": list(my_moves)}], "opp_team": [OPP_MEMBER],
        "iterations": 60,
    })
    sess = main._session  # pylint: disable=protected-access
    _wait(sess)
    action, children = next((a, c) for a, c in sess.root.children.items() if tuple(a) == (ActionType.MOVE, 0))
    node = children[0]
    node.opp_moves = {TACKLE: 1}
    node.snapshot.opp_move_idx = TACKLE
    return sess, node, action


def test_spite_pp_suggests_four_less_on_the_move_used_that_turn(client):
    """After my Spite the foe's Tackle shows what it paid plus Spite's 4, Tail Whip the root's"""
    sess, node, _ = _spite_node(client)
    tackle, tail_whip = _foe_pp(sess.battle_array)
    path = [{"node_id": str(id(node)), "opp_move": "Tackle"}]
    rows = client.post("/spite_pp", json={"node_id": str(id(node)), "path": path}).json()["rows"]
    assert [r["slot"] for r in rows] == [0] and rows[0]["name"] == "Squirtle"
    assert [(m["move_slot"], m["name"], m["pp"]) for m in rows[0]["moves"]] == [
        (0, "Tackle", tackle - 5), (1, "Tail Whip", tail_whip)
    ]


def test_spite_pp_is_empty_without_my_spite(client):
    """Continue asks nothing when no step of the path is a Spite"""
    _, node, _ = _spite_node(client, ("Scratch", "Growl", "", ""))
    path = [{"node_id": str(id(node)), "opp_move": "Tackle"}]
    assert client.post("/spite_pp", json={"node_id": str(id(node)), "path": path}).json() == {
        "rows": []
    }


def test_continue_takes_the_pp_i_set(client):
    """opp_pp overrides the arithmetic for that move only"""
    sess, node, _ = _spite_node(client)
    tackle, _tail_whip = _foe_pp(sess.battle_array)
    path = [{"node_id": str(id(node)), "opp_move": "Tackle"}]
    assert _continue_foe_pp(client, sess, node, path=path, opp_pp={"0:1": 0}) == [tackle - 1, 0]


def test_continue_without_pp_takes_the_spite_guess(client):
    """A click on an outcome sets no PP: my Spite cuts the move the dialog would have suggested"""
    sess, node, _ = _spite_node(client)
    tackle, tail_whip = _foe_pp(sess.battle_array)
    path = [{"node_id": str(id(node)), "opp_move": "Tackle"}]
    assert _continue_foe_pp(client, sess, node, path=path) == [tackle - 5, tail_whip]


# ─── worth (WORTH_PLAN.md Step 4) ───────────────────────────────────────────────

WORTH_REQ = {"my_team": [TEAM_MEMBER, {**TEAM_MEMBER, "name": "Squirtle", "ability": "Torrent"}],
             "trainer": "Gym Leader Roark 1", "starter": "Monferno", "player": "Male"}


def _wait_worth():
    job = main._worth_job  # pylint: disable=protected-access
    job.thread.join(10)
    return job.status()


WORTH_NET = object()  # what the worth job is handed as its network; the fakes below don't search


@pytest.fixture
def worth_net(monkeypatch):
    """A network for the worth job: the client runs without one, and without one worth isn't computed"""
    monkeypatch.setattr(main, "_search_net", lambda: WORTH_NET)


@pytest.mark.usefixtures("worth_net")
def test_worth_runs_and_reports_by_name(client, monkeypatch):
    """A worth job reports each member's worth and its now / later split by name, with progress. It searches
    with the network, at WORTH_ITERATIONS"""
    seen = {}

    def fake(team, trainer, starter, player, cache, progress, stop, net, iterations):
        seen.update(names=[m["name"] for m in team], trainer=trainer, starter=starter, player=player, net=net,
                    iterations=iterations)
        cache["some sub-battle"] = 0.5
        progress(3, 3)
        plan = [{"split": "Wake", "name": "Charizard", "level": 44, "moves": [["Flamethrower", 0.5], ["Roar", None]]}]
        return [150, 40], [{"now": 100.4, "later": 49.6, "drops": [], "plans": plan, "pairs": {1: 0.02}},
                           {"now": 40, "later": 0, "drops": [], "plans": [], "pairs": {0: -0.01}}]
    monkeypatch.setattr(main, "compute_worth_values", fake)
    res = client.post("/worth", json=WORTH_REQ).json()
    assert res["status"] == "started"
    status = _wait_worth()
    assert seen == {"names": ["Charmander", "Squirtle"], "trainer": "Gym Leader Roark 1",
                    "starter": "Chimchar", "player": "Male",  # the starter's line, by its first stage
                    "net": WORTH_NET, "iterations": main.WORTH_ITERATIONS}
    assert status["running"] is False and status["error"] is None and (status["done"], status["total"]) == (3, 3)
    assert status["result"] == {
        "Charmander": {"worth": 150, "now": 100, "later": 50, "partners": [["Squirtle", round(100 * 0.02 / main.WORTH_D_REF)]],
                       "plans": [{"split": "Wake", "name": "Charizard", "level": 44,
                                  "moves": [["Flamethrower", 0.5], ["Roar", None]]}]},
        "Squirtle": {"worth": 40, "now": 40, "later": 0, "partners": [], "plans": []}}  # a negative pair isn't one


@pytest.mark.usefixtures("worth_net")
def test_worth_cache_is_saved_next_to_the_box_and_read_back(client, monkeypatch, tmp_path):
    """The sub-battle cache lands beside the (redirected) box, and the next run starts from it"""
    seen = []

    def fake(team, trainer, starter, player, cache, progress, stop, **_):
        seen.append(dict(cache))
        cache["sub-battle %d" % len(seen)] = 0.25
        return [1, 1], [{"now": 1, "later": 0, "drops": [], "plans": [], "pairs": {}}] * 2
    monkeypatch.setattr(main, "compute_worth_values", fake)
    client.post("/worth", json=WORTH_REQ)
    _wait_worth()
    path = tmp_path / "worth_cache.json"
    assert json.loads(path.read_text()) == {"sub-battle 1": 0.25}
    monkeypatch.setattr(main, "_worth_cache", None)  # as after a restart
    client.post("/worth", json=WORTH_REQ)
    _wait_worth()
    assert seen[1] == {"sub-battle 1": 0.25}


def test_worth_without_the_network_stays_at_the_default(client, monkeypatch):
    """No network (the client runs without one): nothing is computed, since the rollout way takes tens of
    minutes. The job ends with a message, and every member keeps the default worth"""
    def never(*_args, **_kw):
        raise AssertionError("computed worth without the network")
    monkeypatch.setattr(main, "compute_worth_values", never)
    assert client.post("/worth", json=WORTH_REQ).json()["status"] == "started"
    status = _wait_worth()
    assert status["running"] is False and status["result"] is None
    assert status["error"] == main.WORTH_NO_NETWORK and str(main.DEFAULT_WORTH) in main.WORTH_NO_NETWORK


@pytest.mark.parametrize("change,error", [
    ({"trainer": "Nobody"}, "Unknown trainer Nobody"),
    ({"my_team": []}, "The party is empty"),
    ({"starter": "Pikachu"}, "ValueError: Not a run's starter and player: Pichu, Male"),
    ({"my_team": [{**TEAM_MEMBER, "name": "NotAPokemon"}]}, None),
])
def test_worth_refuses_a_bad_request(client, change, error):
    """Bad input is an error answer and no job"""
    res = client.post("/worth", json={**WORTH_REQ, **change}).json()
    assert res["status"] == "error"
    if error:
        assert res["error"] == error
    assert main._worth_job is None  # pylint: disable=protected-access


def test_worth_refused_while_a_search_runs(client, monkeypatch):
    """The search stays the only engine thread"""
    import threading  # pylint: disable=import-outside-toplevel

    class Running:  # pylint: disable=too-few-public-methods
        running = True
        stop_event = threading.Event()
        thread = None
    monkeypatch.setattr(main, "_session", Running())
    assert client.post("/worth", json=WORTH_REQ).json() == {"status": "error", "error": "Stop the search first"}


def _until_stopped(team, trainer, starter, player, cache, progress, stop, **_):
    """A worth computation that runs until it's told to stop"""
    import time  # pylint: disable=import-outside-toplevel
    for _ in range(500):
        if stop():
            return None
        time.sleep(0.01)
    return [1, 1], [{"now": 1, "later": 0, "drops": [], "plans": [], "pairs": {}}] * 2


@pytest.mark.usefixtures("worth_net")
def test_starting_a_search_stops_worth(client, monkeypatch):
    """A search started during a worth job stops it first, and the job ends without a result"""
    monkeypatch.setattr(main, "compute_worth_values", _until_stopped)
    assert client.post("/worth", json=WORTH_REQ).json()["status"] == "started"
    job = main._worth_job  # pylint: disable=protected-access
    res = client.post("/start", json={"my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER], "iterations": 10})
    assert res.json()["status"] == "started"
    assert not job.thread.is_alive()  # stopped before the search began
    assert job.status()["running"] is False and job.status()["result"] is None


@pytest.mark.usefixtures("worth_net")
def test_a_new_worth_request_replaces_the_running_one(client, monkeypatch):
    """The party changed: the running job stops and a new one starts"""
    monkeypatch.setattr(main, "compute_worth_values", _until_stopped)
    first = client.post("/worth", json=WORTH_REQ).json()
    old = main._worth_job  # pylint: disable=protected-access
    second = client.post("/worth", json=WORTH_REQ).json()
    assert second == {"status": "started", "id": first["id"] + 1}
    assert not old.thread.is_alive() and old.status()["result"] is None
    main._worth_job.stop_event.set()  # pylint: disable=protected-access
    _wait_worth()


@pytest.mark.usefixtures("worth_net")
def test_websocket_sends_worth_status(client, monkeypatch):
    """The websocket's status carries the worth job"""
    monkeypatch.setattr(main, "compute_worth_values",
                        lambda *a, **k: ([7, 8], [{"now": 7, "later": 0, "drops": [], "plans": [], "pairs": {}}] * 2))
    client.post("/worth", json=WORTH_REQ)
    _wait_worth()
    with client.websocket_connect("/ws") as ws:
        msg = ws.receive_json()
    assert msg["worth"]["result"]["Charmander"]["worth"] == 7


# ─── best party (docs/PARTY_PLAN.md Step 4) ─────────────────────────────────────

BOX_MEMBER = {"id": "b0", "name": "Charmander", "gender": "Male", "nature": "Hardy", "ability": "Blaze",
              "level": 10, "moves": ["Scratch", "Growl", "Ember"]}
PARTY_REQ = {"box": [BOX_MEMBER, {**BOX_MEMBER, "id": "b1", "name": "Squirtle", "ability": "Torrent"},
                     {**BOX_MEMBER, "id": "b2", "name": "Bulbasaur", "ability": "Overgrow", "dead": True}],
             "bag": {"Oran Berry": 1}, "current": [TEAM_MEMBER],
             "trainer": "Gym Leader Roark 1", "starter": "Monferno", "player": "Male"}
PICK = {"party": [{"id": "b0", "name": "Charmeleon", "level": 16}], "value": 0.5, "win": 0.8, "dead": 0.2}
NOBODY = f"No living Pokémon at or under the level cap ({main.SPLIT_TOP['Roark']})"


def _wait_party():
    job = main._party_job  # pylint: disable=protected-access
    job.thread.join(10)
    return job.status()


@pytest.mark.usefixtures("worth_net")
def test_best_party_runs_and_reports(client, monkeypatch):
    """The box, the bag and the Setup party go to the picker, with the starter's line by its first stage, the
    network and worth's sub-battle cache. Its stages show as progress, and its result comes back whole"""
    seen = {}

    def fake(box, trainer, starter, player, bag, net, current, cache, progress, stop):
        seen.update(ids=[m["id"] for m in box], dead=[m["dead"] for m in box], trainer=trainer,
                    starter=starter, player=player, bag=bag, net=net, current=[m["name"] for m in current],
                    stop=stop())
        cache["a price's sub-battle"] = 0.5
        progress("parties", 2, 4)
        return PICK
    monkeypatch.setattr(main, "pick_best_party", fake)
    res = client.post("/best_party", json=PARTY_REQ).json()
    assert res == {"status": "started", "id": 1}
    status = _wait_party()
    assert seen == {"ids": ["b0", "b1", "b2"], "dead": [False, False, True], "trainer": "Gym Leader Roark 1",
                    "starter": "Chimchar", "player": "Male", "bag": {"Oran Berry": 1}, "net": WORTH_NET,
                    "current": ["Charmander"], "stop": False}
    assert status["running"] is False and status["error"] is None and status["result"] == PICK
    assert (status["stage"], status["done"], status["total"], status["trainer"]) == (
        "parties", 2, 4, "Gym Leader Roark 1")
    assert main._worth_cache == {"a price's sub-battle": 0.5}  # pylint: disable=protected-access


@pytest.mark.usefixtures("worth_net")
def test_best_party_with_no_setup_party_checks_none(client, monkeypatch):
    seen = {}

    def fake(*_args, current, **_kw):
        seen["current"] = current
        return PICK
    monkeypatch.setattr(main, "pick_best_party", fake)
    client.post("/best_party", json={**PARTY_REQ, "current": []})
    _wait_party()
    assert seen == {"current": None}


@pytest.mark.parametrize("change,error", [
    ({"trainer": "Nobody"}, "Unknown trainer Nobody"),
    ({"box": [{**BOX_MEMBER, "level": 90}]}, NOBODY),
    ({"box": [{**BOX_MEMBER, "dead": True}]}, NOBODY),
    ({"starter": "Pikachu"}, "ValueError: Not a run's starter and player: Pichu, Male"),
])
def test_best_party_refuses_a_bad_request(client, change, error):
    """Bad input is an error answer and no job"""
    res = client.post("/best_party", json={**PARTY_REQ, **change}).json()
    assert res == {"status": "error", "error": error}
    assert main._party_job is None  # pylint: disable=protected-access


def test_best_party_refuses_a_trainer_the_engine_cant_run(client, monkeypatch):
    monkeypatch.setattr(main, "trainer_lacks", lambda team, items: ["Mystery Move"])
    res = client.post("/best_party", json=PARTY_REQ).json()
    assert res == {"status": "error", "error": "Not supported yet: Mystery Move"}


def test_best_party_refused_while_a_search_runs(client, monkeypatch):
    import threading  # pylint: disable=import-outside-toplevel

    class Running:  # pylint: disable=too-few-public-methods
        running = True
        stop_event = threading.Event()
        thread = None
    monkeypatch.setattr(main, "_session", Running())
    res = client.post("/best_party", json=PARTY_REQ).json()
    assert res == {"status": "error", "error": "Stop the search first"}


def test_best_party_without_the_network_says_so(client, monkeypatch):
    def never(*_args, **_kw):
        raise AssertionError("picked without the network")
    monkeypatch.setattr(main, "pick_best_party", never)
    client.post("/best_party", json=PARTY_REQ)
    status = _wait_party()
    assert status["running"] is False and status["result"] is None
    assert status["error"] == main.PARTY_NO_NETWORK


def _picks_until_stopped(*_args, stop, **_kw):
    """A pick that runs until it's told to stop, then returns None as best_party does"""
    import time  # pylint: disable=import-outside-toplevel
    for _ in range(500):
        if stop():
            return None
        time.sleep(0.01)
    return PICK


@pytest.mark.usefixtures("worth_net")
def test_a_search_stops_the_best_party(client, monkeypatch):
    monkeypatch.setattr(main, "pick_best_party", _picks_until_stopped)
    assert client.post("/best_party", json=PARTY_REQ).json()["status"] == "started"
    job = main._party_job  # pylint: disable=protected-access
    res = client.post("/start", json={"my_team": [TEAM_MEMBER], "opp_team": [OPP_MEMBER], "iterations": 10})
    assert res.json()["status"] == "started"
    assert not job.thread.is_alive() and job.status()["running"] is False and job.status()["result"] is None


@pytest.mark.usefixtures("worth_net")
def test_the_best_party_stops_worth_and_worth_waits_for_it(client, monkeypatch):
    monkeypatch.setattr(main, "compute_worth_values", _until_stopped)
    monkeypatch.setattr(main, "pick_best_party", _picks_until_stopped)
    client.post("/worth", json=WORTH_REQ)
    worth_job = main._worth_job  # pylint: disable=protected-access
    assert client.post("/best_party", json=PARTY_REQ).json()["status"] == "started"
    assert not worth_job.thread.is_alive()
    res = client.post("/worth", json=WORTH_REQ).json()
    assert res == {"status": "error", "error": "Wait for the best party first"}
    assert client.post("/best_party/stop").json() == {"status": "stopped"}
    assert _wait_party()["running"] is False


@pytest.mark.usefixtures("worth_net")
def test_the_best_party_waits_for_the_warm_up(client, monkeypatch):
    """Its time limit starts once the engine has compiled"""
    import time  # pylint: disable=import-outside-toplevel
    monkeypatch.setattr(main, "pick_best_party", lambda *_args, **_kw: PICK)
    monkeypatch.setattr(main, "_warmup_running", True)
    client.post("/best_party", json=PARTY_REQ)
    job = main._party_job  # pylint: disable=protected-access
    time.sleep(0.5)
    assert job.running and job.status()["stage"] == "warm-up"
    monkeypatch.setattr(main, "_warmup_running", False)
    assert _wait_party()["result"] == PICK


@pytest.mark.usefixtures("worth_net")
def test_the_websocket_sends_the_best_party(client, monkeypatch):
    monkeypatch.setattr(main, "pick_best_party", lambda *_args, **_kw: PICK)
    client.post("/best_party", json=PARTY_REQ)
    _wait_party()
    with client.websocket_connect("/ws") as ws:
        msg = ws.receive_json()
    assert msg["best_party"]["result"] == PICK and msg["best_party"]["id"] == 1
