"""SearchEngine/party.py, the best party (docs/PARTY_PLAN.md Step 2). The stages run on a stand-in whose
estimates come from a formula, so a test says what the best party is; one test runs the real estimates"""
from types import SimpleNamespace
import pytest
import SearchEngine.party as party_mod
from SearchEngine.party import (
    best_party, leveled, evolutions, item_pool, members_of, teachable, before_the_boss, fight_exp, safe_top,
    Fight, KEEP, WIDE_FROM, WIDE_KEEP, LONG, TOP, _Builder, _Logic, _complete,
)
from SearchEngine.matchups import Grid
from DataBase.loader import pkDB, moveDB
from Models.idx_const import DEFAULT_WORTH
from NeuralNetwork.scenarios import SPLIT_TOP, TRAINERS
from Utils.exp_tables import EXP_TABLE

TRAINER = "Gym Leader Roark 1"
CAP = SPLIT_TOP["Roark"]
NAMES = ("Bidoof", "Starly", "Shinx", "Budew", "Geodude", "Zubat", "Machop", "Psyduck", "Ponyta", "Abra",
         "Kricketot", "Cranidos", "Shieldon", "Pachirisu", "Buizel", "Cherubi", "Shellos", "Drifloon",
         "Buneary", "Glameow", "Chingling", "Stunky", "Bonsly", "Happiny", "Chatot", "Gible", "Munchlax",
         "Riolu", "Hippopotas", "Skorupi", "Croagunk", "Carnivine", "Finneon", "Mantyke", "Snover",
         "Charmander", "Squirtle", "Bulbasaur", "Pikachu", "Eevee")
STEP = 2 ** -10  # a level's worth in the stand-ins' formulas, exact in floating point


def _mon(i, name, level=10, item=None, **kw):
    moves = [m for _, m in pkDB[name]["learnset"] if m in moveDB][:2]
    return {"id": f"m{i}", "name": name, "gender": "Male", "nature": "Hardy",
            "ability": pkDB[name]["abilities"][0], "level": level, "moves": moves, "ivs": None, "item": item,
            "friendship": 70, "exp": None, "dead": False, **kw}


def _box(n, **kw):
    return [_mon(i, NAMES[i], **kw) for i in range(n)]


class Stand:
    """Estimates from score(party): no engine, no network. The member screen ranks by "strength".
    clean(party): whether the outcome is every battle won with no death (None: never). long(party): the LONG
    search's value instead of score's"""

    def __init__(self, score, clean=None, long=None):
        self.score, self.clean, self.long = score, clean, long

    def read(self, party):
        """The read"""
        return self.score(party)

    def search(self, party, iterations, _seeds):
        """Every search"""
        if iterations == LONG and self.long is not None:
            return self.long(party)
        return self.score(party)

    def outcome(self, party, _iterations, _seeds):
        """The check's"""
        value = self.search(party, LONG, 1)
        if self.clean is not None and self.clean(party):
            return value, 1.0, 0.0
        return value, 0.75, 0.5

    def effects(self, team, _per_member, _stop, _cache):
        """The member screen"""
        return [m.get("strength", 0) for m in team]


def _levels(party):
    return STEP * sum(m["level"] for m in party)


def _pick(box, score=_levels, **kw):
    """best_party on the stand-in, the logic off unless asked (the stages' own tests)"""
    kw.setdefault("prices", {})
    kw.setdefault("logic", False)
    trainer, stand = kw.pop("trainer", TRAINER), Stand(score, kw.pop("clean", None), kw.pop("long", None))
    return best_party(box, trainer, "Chimchar", "Male", kw.pop("bag", {}), None, fight=stand, **kw)


def test_a_box_of_six_comes_back_whole():
    box = _box(6)
    out = _pick(box)
    assert sorted(m["id"] for m in out["party"]) == sorted(m["id"] for m in box)
    assert out["left_out"] == [] and out["prices"] == "given"


def test_a_smaller_box_brings_everyone():
    out = _pick(_box(4))
    assert len(out["party"]) == 4


def test_the_dead_and_the_over_cap_are_left_out():
    box = _box(6) + [_mon(40, "Gible", strength=9, dead=True), _mon(41, "Riolu", level=CAP + 1, strength=9)]
    out = _pick(box, lambda p: sum(m.get("strength", 0) for m in p) + _levels(p))
    ids = {m["id"] for m in out["party"]}
    assert "m40" not in ids and "m41" not in ids
    assert [m["id"] for m in out["left_out"]] == ["m41"] and "level cap" in out["left_out"][0]["why"]


def test_a_box_with_nobody_to_bring_is_refused():
    with pytest.raises(ValueError):
        _pick([_mon(0, "Gible", level=CAP + 5)])


def test_a_trainer_the_engine_cant_run_is_refused(monkeypatch):
    monkeypatch.setattr(party_mod, "trainer_lacks", lambda team, items: ["Mystery Move"])
    with pytest.raises(ValueError, match="Not supported yet: Mystery Move"):
        _pick(_box(6))


def test_no_network_is_refused():
    with pytest.raises(ValueError):
        best_party(_box(6), TRAINER, "Chimchar", "Male", {}, None, prices={})


def test_the_lead_goes_in_front():
    box = _box(8)
    out = _pick(box, lambda p: (0.2 if p[0]["id"] == "m5" else 0.0) + _levels(p))
    assert out["party"][0]["id"] == "m5"


def test_levels_never_go_down_or_over_the_cap():
    box = [_mon(i, NAMES[i], level=lv) for i, lv in enumerate((5, 9, 12, CAP, 14, 7, 11))]
    out = _pick(box, lambda p: STEP * sum(min(m["level"], 12) ** 1.5 for m in p) / 30)
    own = {m["id"]: m["level"] for m in box}
    for mon in out["party"]:
        assert own[mon["id"]] <= mon["level"] <= CAP
        assert mon["was"]["level"] == own[mon["id"]]


def test_at_the_gym_leader_everyone_goes_to_the_cap():
    """Your call, 2026-11-26: no levels taken back for the Gym Leader, though each one is only worth STEP"""
    box = [_mon(i, NAMES[i], level=lv) for i, lv in enumerate((5, 9, 12, CAP, 14, 7))]
    out = _pick(box)
    assert out["level_ups"] == sum(CAP - m["level"] for m in box)
    assert all(m["level"] == CAP for m in out["party"])


def test_at_the_gym_leader_levels_that_dont_matter_go_to_the_cap_too():
    out = _pick(_box(6, level=8), lambda p: 0.5)
    assert all(m["level"] == CAP for m in out["party"])


def test_no_item_is_given_twice():
    """One Leftovers, two Sitrus Berries: the bag's copies, never more. Quick Claw leaves it to luck"""
    worth_of = {"Leftovers": 0.1, "Sitrus Berry": 0.05, "Quick Claw": 0.2}
    out = _pick(_box(6), lambda p: sum(worth_of.get(m["item"], 0) for m in p) + _levels(p),
                bag={"Leftovers": 1, "Sitrus Berry": 2, "Quick Claw": 3, "Potion": 4})
    items = [m["item"] for m in out["party"]]
    assert items.count("Leftovers") == 1 and items.count("Sitrus Berry") == 2
    assert "Quick Claw" not in items and "Potion" not in items


def test_a_member_keeps_its_item_when_nothing_gains():
    box = _box(6)
    box[2]["item"] = "Oran Berry"
    out = _pick(box)
    assert {m["id"]: m["item"] for m in out["party"]}["m2"] == "Oran Berry"


def test_item_pool_counts_what_the_box_holds():
    box = _box(3)
    box[0]["item"], box[1]["item"] = "Leftovers", "Quick Claw"
    pool = item_pool({"Sitrus Berry": 2, "Leftovers": 0, "Potion": 3}, box)
    assert pool == {"Sitrus Berry": 2, "Leftovers": 1}


def test_a_box_over_keep_is_screened():
    """The screen keeps the KEEP strongest: the ones it leaves out never come back, however good"""
    box = [_mon(i, NAMES[i], strength=20 - i) for i in range(KEEP + 3)]
    late = {m["id"] for m in box[KEEP:]}
    out = _pick(box, lambda p: sum(m["id"] in late for m in p) + _levels(p))
    assert not {m["id"] for m in out["party"]} & late


def test_a_big_box_also_tries_the_wider_list():
    """Over WIDE_FROM members the first WIDE_KEEP get their chance too"""
    box = [_mon(i, NAMES[i], strength=40 - i) for i in range(WIDE_FROM + 2)]
    late = {m["id"] for m in box[KEEP:WIDE_KEEP]}
    out = _pick(box, lambda p: sum(m["id"] in late for m in p) + _levels(p))
    assert len({m["id"] for m in out["party"]} & late) == 6


def test_prices_come_from_the_box_worth(monkeypatch):
    calls = []

    def fake_worth(party, *_args, **_kw):
        calls.append(len(party))
        return [150] * len(party), None
    monkeypatch.setattr(party_mod, "worth", fake_worth)
    box = _box(7)
    out = _pick(box, prices=None)
    assert calls == [7] and out["prices"] == "box" and all(m["worth"] == 150 for m in out["party"])


def test_prices_out_of_time_are_the_default(monkeypatch):
    monkeypatch.setattr(party_mod, "worth", lambda *_args, **_kw: None)
    out = _pick(_box(6), prices=None)
    assert out["prices"] == "default" and all(m["worth"] == DEFAULT_WORTH for m in out["party"])


def test_the_current_party_is_checked():
    box = _box(8)
    good = _pick(box, current=box[:6])
    assert good["current"] is not None and not good["keep_current"]  # the pick raises every level
    flat = _pick(box, lambda p: 0.5, current=box[:6])
    assert flat["keep_current"]


def test_it_stops_with_the_best_so_far_when_time_runs_out():
    ticks = [0.0]

    def now():
        ticks[0] += 1.0
        return ticks[0]
    box = _box(KEEP + 2)
    out = _pick(box, limit=40, now=now)
    assert out["stopped"] and len({m["id"] for m in out["party"]}) == 6
    assert {m["id"] for m in out["party"]} <= {m["id"] for m in box}


def test_stop_ends_it():
    assert _pick(_box(8), stop=lambda: True) is None


def test_members_of_leaves_out_what_the_engine_lacks():
    box = _box(2)
    box[1]["moves"] = ["Not A Move"]
    members, left_out = members_of(box, CAP)
    assert [m["id"] for m in members] == ["m0"]
    assert left_out[0]["id"] == "m1" and "Not A Move" in left_out[0]["why"]


FOUR = ["Scratch", "Growl", "Ember", "Smokescreen"]


def test_a_level_up_evolves():
    mon = _mon(0, "Charmander", level=15, exp=1000, ability="Blaze", moves=FOUR)
    out, offers = leveled(mon, 16)
    assert out["name"] == "Charmeleon" and out["level"] == 16
    assert out["ability"] == pkDB["Charmeleon"]["abilities"][pkDB["Charmander"]["abilities"].index("Blaze")]
    assert out["moves"] == FOUR and mon["name"] == "Charmander"
    assert out["exp"] == int(EXP_TABLE[pkDB["Charmeleon"]["growth"], 16])
    assert offers == [(16, m) for lv, m in pkDB["Charmeleon"]["learnset"]
                      if lv == 16 and m in moveDB and m not in FOUR]


def test_a_long_level_up_evolves_twice():
    out, _ = leveled(_mon(0, "Charmander", level=10), 40)
    assert out["name"] == "Charizard"


def test_no_level_up_changes_nothing():
    mon = _mon(0, "Charmander", level=15, exp=1000)
    out, offers = leveled(mon, 15)
    assert out == mon and offers == []


def test_an_empty_slot_takes_the_move_as_the_game_does():
    """Fewer than four moves: the game teaches it without asking. Four: it's only offered"""
    out, offers = leveled(_mon(0, "Charmander", level=10, moves=FOUR[:3]), CAP)
    assert out["moves"] == FOUR[:3] + ["Metal Claw"]
    assert offers[:2] == [(11, "Metal Claw"), (14, "Bite")]
    out, _ = leveled(_mon(0, "Charmander", level=10, moves=FOUR), CAP)
    assert out["moves"] == FOUR


def _charmander_box():
    return [_mon(0, "Charmander", level=10, moves=FOUR)] + [_mon(i, NAMES[i]) for i in range(1, 6)]


def _knows(party, move):
    """Whether the Charmander knows it (Shinx learns Bite by itself)"""
    return any(move in m["moves"] for m in party if m["id"] == "m0")


def test_a_level_up_move_that_helps_is_learned():
    """And a stronger hit isn't doubted"""
    out = _pick(_charmander_box(), lambda p: 0.1 * _knows(p, "Bite") + _levels(p))
    mon = {m["id"]: m for m in out["party"]}["m0"]
    assert "Bite" in mon["moves"] and mon["level"] >= 14
    assert [(x["move"], x["at"]) for x in mon["learns"]] == [("Bite", 14)]
    assert mon["learns"][0]["replaces"] in FOUR and mon["learns"][0]["replaces"] not in mon["moves"]
    assert mon["was"]["moves"] == FOUR and "Bite" not in mon["skips"]
    assert mon["learns"][0]["doubt"] == [] and mon["learns"][0]["without"] is None


def test_a_bad_level_up_move_is_skipped():
    out = _pick(_charmander_box(), lambda p: -0.1 * _knows(p, "Bite") + _levels(p))
    mon = {m["id"]: m for m in out["party"]}["m0"]
    assert mon["moves"] == FOUR and mon["learns"] == []
    offered = [m for lv, m in leveled(_charmander_box()[0], mon["level"])[1]]
    assert mon["skips"] == offered


def test_a_move_that_doesnt_gain_isnt_learned():
    out = _pick(_charmander_box(), lambda p: 0.5)
    assert all(m["learns"] == [] for m in out["party"] if m["id"] == "m0")


def test_luck_moves_arent_taught():
    assert not teachable("Double Team") and not teachable("Fissure") and teachable("Bite")


@pytest.mark.parametrize("name, level, item", [("Charmander", 15, "Everstone"), ("Tyrogue", 19, None),
                                               ("Nincada", 19, None)])
def test_what_doesnt_evolve_by_level(name, level, item):
    """An Everstone, and a level evolution with more than one choice (Tyrogue's stats, Nincada's slot)"""
    out, _ = leveled(_mon(0, name, level=level, item=item), level + 5)
    assert out["name"] == name


def test_kirlia_takes_its_level_evolution():
    out, _ = leveled(_mon(0, "Kirlia", level=29), 30)
    assert out["name"] == "Gardevoir"


def _stand_in_net():
    """The app's network's two calls: a value from the position, even priors"""
    def leaf_value(battle_array):
        return float(int(battle_array.sum()) % 7) / 10, 0.5, 0.0

    def leaf_policy(battle_array, mask, priors):
        priors[:] = 1.0 / len(priors)
        assert mask
        return leaf_value(battle_array)
    return SimpleNamespace(path="stand_in.npz", policy=(), leaf_value=leaf_value, leaf_policy=leaf_policy)


def test_the_real_estimates_run():
    """Fight builds the battle as the app does and searches it with the policy: the read, a few iterations,
    the cache, and the member screen"""
    fight = Fight(TRAINER, _stand_in_net())
    party = [dict(m, worth=100) for m in _box(3, level=CAP)]
    assert 0.0 <= fight.read(party) <= 1.0
    value, win, dead = fight.outcome(party, 3, 2)
    assert 0.0 <= value <= 1.0 and 0.0 <= win <= 1.0 and dead >= 0.0
    assert fight.outcome(party, 3, 2) == (value, win, dead)  # from the cache
    effects = fight.effects(party, 1, None, {}, iterations=2)
    assert len(effects) == 3


# ─── before the Gym Leader ──────────────────────────────────────────────────────

EARLY = "Lucas 1-P"  # Roark's split, before Roark


def _start_of(name, level):
    return int(EXP_TABLE[pkDB[name]["growth"], level])


def test_which_fights_come_before_the_boss():
    assert before_the_boss(EARLY) and before_the_boss("Elite Four Aaron 1")  # Aaron 1 is in Fantina's split
    assert not before_the_boss(TRAINER) and not before_the_boss("Champion Cynthia 1-1")
    assert not any(before_the_boss(t) for t, e in TRAINERS.items() if e["split"] == "Champion")


def test_fight_exp_is_every_foe_beaten_alone():
    expected = sum(pkDB[f["name"]]["base exp"] * f["level"] // 7 * 3 // 2 for f in TRAINERS[EARLY]["team"])
    assert fight_exp(EARLY) == expected > 0


def test_safe_top():
    """Unknown exp counts as one short of the next level, also at a level it's raised to"""
    gain = 100
    limit = _start_of("Bidoof", CAP + 1)
    assert safe_top(_mon(0, "Bidoof", level=CAP), CAP, gain) is None
    assert safe_top(_mon(0, "Bidoof", level=CAP, exp=_start_of("Bidoof", CAP)), CAP, gain) == CAP
    top = safe_top(_mon(0, "Bidoof", level=10), CAP, gain)
    assert 10 <= top < CAP and _start_of("Bidoof", top + 1) - 1 + gain < limit
    assert _start_of("Bidoof", top + 2) - 1 + gain >= limit


def _early_box(**kw):
    return [_mon(i, NAMES[i], level=10, exp=_start_of(NAMES[i], 10), **kw) for i in range(6)]


def test_a_member_the_fight_could_push_past_the_cap_is_kept_back():
    box = _early_box() + [_mon(6, "Gible", level=CAP, strength=9)]
    out = _pick(box, lambda p: sum(m.get("strength", 0) for m in p) + _levels(p), trainer=EARLY,
                clean=lambda p: True)
    assert out["before_the_boss"] and (out["win"], out["dead"]) == (1.0, 0.0)
    assert "m6" not in {m["id"] for m in out["party"]}
    assert [m["id"] for m in out["kept_back"]] == ["m6"] and out["warnings"] == []


def test_a_kept_back_member_comes_when_the_clean_win_needs_it():
    box = _early_box() + [_mon(6, "Gible", level=CAP, strength=9)]
    out = _pick(box, lambda p: sum(m.get("strength", 0) for m in p) + _levels(p), trainer=EARLY,
                clean=lambda p: any(m["id"] == "m6" for m in p))
    assert "m6" in {m["id"] for m in out["party"]} and (out["win"], out["dead"]) == (1.0, 0.0)
    assert [m["id"] for m in out["warnings"]] == ["m6"] and out["kept_back"] == []
    assert {m["id"]: m["level"] for m in out["party"]}["m6"] == CAP  # never raised


def test_before_the_boss_a_clean_win_needs_no_level_ups():
    """And the parties are compared at their own levels: the six highest go"""
    box = [_mon(i, NAMES[i], level=lv) for i, lv in enumerate((9, 12, 6, 11, 13, 7, 10, 12))]
    out = _pick(box, trainer=EARLY, clean=lambda p: True)
    assert out["level_ups"] == 0 and (out["win"], out["dead"]) == (1.0, 0.0)
    assert sorted(m["level"] for m in out["party"]) == [9, 10, 11, 12, 12, 13]


def test_before_the_boss_the_fewest_levels_for_a_clean_win():
    box = _early_box()
    tops = [safe_top(m, CAP, fight_exp(EARLY)) for m in box]
    assert sum(t - 10 for t in tops) >= 6
    out = _pick(box, trainer=EARLY, clean=lambda p: sum(m["level"] for m in p) >= 60 + 6)
    assert out["level_ups"] == 6 and (out["win"], out["dead"]) == (1.0, 0.0)
    top = {m["id"]: t for m, t in zip(box, tops)}
    assert all(10 <= m["level"] <= top[m["id"]] for m in out["party"])


def test_before_the_boss_a_move_doesnt_hold_its_level():
    """A clean win at its own level: the move a level-up would teach is skipped with the level"""
    box = [_mon(0, "Charmander", level=10, moves=FOUR, exp=_start_of("Charmander", 10))] + _early_box()[1:]
    assert safe_top(box[0], CAP, fight_exp(EARLY)) >= 14
    out = _pick(box, lambda p: 0.1 * _knows(p, "Bite") + _levels(p), trainer=EARLY, clean=lambda p: True)
    mon = {m["id"]: m for m in out["party"]}["m0"]
    assert mon["level"] == 10 and mon["moves"] == FOUR and mon["learns"] == []


def test_before_the_boss_levels_that_dont_change_the_odds_go():
    """The wins and deaths are what count there: levels that only raise the value are taken back"""
    out = _pick(_early_box(), trainer=EARLY)
    assert out["level_ups"] == 0 and (out["win"], out["dead"]) == (0.75, 0.5)


def test_the_same_box_before_roark_himself_goes_to_the_cap():
    box = _early_box()
    out = _pick(box)
    assert out["level_ups"] == sum(CAP - m["level"] for m in box)


def test_a_move_the_long_search_doesnt_confirm_isnt_learned():
    """The short search likes Bite, the long one doesn't: a short search's gain can be noise"""
    out = _pick(_charmander_box(), lambda p: 0.1 * _knows(p, "Bite") + _levels(p), long=_levels)
    mon = {m["id"]: m for m in out["party"]}["m0"]
    assert "Bite" not in mon["moves"]
    confirmed = _pick(_charmander_box(), lambda p: 0.1 * _knows(p, "Bite") + _levels(p),
                      long=lambda p: 0.05 * _knows(p, "Bite") + _levels(p))
    assert "Bite" in {m["id"]: m for m in confirmed["party"]}["m0"]["moves"]


def test_an_item_the_long_search_doesnt_confirm_isnt_given():
    def short(p):
        return 0.1 * sum(m["item"] == "Leftovers" for m in p) + _levels(p)
    out = _pick(_box(6), short, bag={"Leftovers": 1}, long=_levels)
    assert all(m["item"] != "Leftovers" for m in out["party"])
    out = _pick(_box(6), short, bag={"Leftovers": 1}, long=short)
    assert sum(m["item"] == "Leftovers" for m in out["party"]) == 1


# ─── the logic (Step 3c) ────────────────────────────────────────────────────────

def _logic_box():
    squirtle = _mon(0, "Squirtle", level=12, moves=["Water Gun", "Tackle"])
    return [squirtle] + [_mon(i, NAMES[i], level=10) for i in range(1, 8)]


def _lead_winners(box):
    grid = Grid([leveled(m, CAP)[0] for m in box], TRAINER)
    return {m["id"] for k, m in enumerate(box) if grid.duels(k)[0].wins}


def test_with_logic_the_lead_wins_its_duel():
    """The search's favourite lead loses to the trainer's first Pokemon; the logic picks one that wins"""
    box = _logic_box()
    winners = _lead_winners(box)
    assert winners and "m1" not in winners

    def score(p):
        return (0.2 if p[0]["id"] == "m1" else 0.0) + _levels(p)
    assert _pick(box, score)["party"][0]["id"] == "m1"
    assert _pick(box, score, logic=True)["party"][0]["id"] in winners


def test_the_result_says_what_each_member_beats():
    out = _pick(_logic_box(), logic=True)
    foes = {f["name"] for f in TRAINERS[TRAINER]["team"]}
    for mon in out["party"]:
        assert set(mon["beats"]) <= foes and set(mon["first"]) <= foes
    assert isinstance(out["combos"], list)
    plain = _pick(_logic_box())
    assert all("beats" in m for m in plain["party"])


def test_the_guard_refuses_a_change_that_loses_a_won_duel():
    box = _logic_box()
    build = _Builder(box, [100] * len(box))
    logic = _Logic(build, list(range(len(box))), {i: CAP for i in range(len(box))},
                   {i: None for i in range(len(box))}, TRAINER)
    before = build.party([0], {0: CAP}, {0: None})
    worse = [dict(before[0], moves=["Tackle"])]
    assert logic.won(before[0]) and logic.keeps(before, before)
    assert not logic.keeps(before, worse)


def test_complete_parties_go_first():
    logic = SimpleNamespace(n_foes=2, answered=lambda c: 2 if 0 in c else 1)
    comps = [(i, j) for i in range(30) for j in range(i + 1, 30)]
    kept = _complete(comps, logic)
    assert kept and all(0 in c for c in kept) and len(kept) >= TOP
    few = SimpleNamespace(n_foes=2, answered=lambda c: 2 if c == (0, 1) else 1)
    assert _complete(comps, few) == comps and _complete(comps, None) == comps


# ─── what the app asks about (Step 3d) ─────────────────────────────────────────

GARDENIA = "Gym Leader Gardenia 1"
PIDGEY_MOVES = ["Tackle", "Sand Attack", "Gust", "Quick Attack"]


def _pidgey_box(moves=None):
    """A Pidgey a level before its evolution, and five others, for Gardenia"""
    pidgey = _mon(0, "Pidgey", level=17, moves=moves or PIDGEY_MOVES)
    return [pidgey] + [_mon(i, NAMES[i], level=20) for i in range(1, 6)]


def _member(out, i="m0"):
    return {m["id"]: m for m in out["party"]}[i]


def test_leveled_holds_off_an_evolution():
    """Cancelled up to 17, Charmander evolves at 18 and is offered its own moves until then"""
    mon = _mon(0, "Charmander", level=15, moves=FOUR)
    assert evolutions(mon, 20) == [(16, "Charmander", "Charmeleon")]
    out, offers = leveled(mon, 20, ("Charmander", 17))
    assert out["name"] == "Charmeleon" and evolutions(mon, 20, ("Charmander", 17)) == [
        (18, "Charmander", "Charmeleon")]
    mine = {lv for lv, m in pkDB["Charmander"]["learnset"]
            if 16 <= lv <= 17 and m in moveDB and m not in FOUR}
    assert {lv for lv, _ in offers if lv <= 17} == mine
    assert leveled(mon, 20, ("Charmander", 20))[0]["name"] == "Charmander"
    assert leveled(mon, 20, ("Charmeleon", 20))[0]["name"] == "Charmeleon"  # only the species named
    assert [(a, b) for _, a, b in evolutions(_mon(0, "Charmander", level=10), 40)] == [
        ("Charmander", "Charmeleon"), ("Charmeleon", "Charizard")]


def test_an_evolution_comes_with_its_held_off_version():
    """Charmander learns Flamethrower at 26, Charmeleon not by then: held off, it learns it"""
    box = [_mon(0, "Charmander", level=15, moves=FOUR)] + [_mon(i, NAMES[i], level=20) for i in range(1, 6)]
    out = _pick(box, lambda p: 0.1 * _knows(p, "Flamethrower") + _levels(p), trainer=GARDENIA)
    mon = _member(out)
    assert mon["name"] == "Charmeleon" and "Flamethrower" not in mon["moves"]
    [evo] = mon["evolves"]
    assert (evo["at"], evo["from"], evo["into"]) == (16, "Charmander", "Charmeleon")
    held = evo["held_off"]
    assert held["name"] == "Charmander" and held["evolves_at"] is None
    assert held["until"] == SPLIT_TOP["Gardenia"]
    assert held["for"] == ["Flamethrower"] and "Flamethrower" in held["moves"]
    assert [x["move"] for x in held["learns"]] == ["Flamethrower"]
    assert held["odds"]["value"] > out["value"]


def test_holding_off_can_wait_for_a_move_then_evolve():
    """Pidgey learns Air Slash at 24, Pidgeotto not by 26: it waits for it, then evolves at 25"""
    def score(p):
        mon = {m["id"]: m for m in p}["m0"]
        return 0.1 * ("Air Slash" in mon["moves"]) + 0.05 * (mon["name"] == "Pidgeotto") + _levels(p)
    out = _pick(_pidgey_box(), score, trainer=GARDENIA)
    [evo] = _member(out)["evolves"]
    held = evo["held_off"]
    assert (evo["at"], held["until"], held["evolves_at"]) == (18, 24, 25)
    assert held["name"] == "Pidgeotto" and held["for"] == ["Air Slash"] and "Air Slash" in held["moves"]


def test_a_member_that_doesnt_evolve_has_nothing_to_ask():
    out = _pick(_box(6, level=CAP))
    assert all(m["evolves"] == [] for m in out["party"])


def test_a_move_that_takes_away_the_only_hit_is_doubted():
    """Feather Dance in place of Gust, Pidgey's only damaging move, with the odds without it"""
    moves = ["Gust", "Sand Attack", "Growl", "Leer"]
    out = _pick(_pidgey_box(moves), lambda p: 0.1 * _knows(p, "Feather Dance") + _levels(p), trainer=GARDENIA)
    [learn] = [x for x in _member(out)["learns"] if x["move"] == "Feather Dance"]
    assert learn["replaces"] == "Gust"
    assert set(learn["doubt"]) == {f["name"] for f in TRAINERS[GARDENIA]["team"]}
    assert learn["without"]["value"] < out["value"]
