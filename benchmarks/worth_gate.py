"""WORTH_PLAN.md Step 5's Gate W1: calibrate D_REF, then play computed worth against worth 100 in the arena.

Three parts, one section:
- Calibration. Worth for the bench set's cost-sample teams (every split, two members or more), on raw effects:
  a member's weighted effect summed over the run's fights, before D_REF. D_REF is their mean, so an average
  member is worth 100. Reports the spread at that D_REF: how many hit the cap, how many land near 0.
- Positions (benchmarks/worth_positions.py): a forced sacrifice, a risk to the ace against a bigger risk to
  fodder, and a clean line, each played at worth 100 and with the spread's 90% and 25% as the ace and the
  fodder.
- Arena. The contested Roark scenarios (three members or more), each played with every worth at 100 and with
  the worth computed at the measured D_REF, same seeds. Win rate, deaths per win and worth lost per win (the
  computed worths of the slots that died, for both arms), paired.

Worth runs one team per worker process, each search single-threaded, like the arena's battles. The default
run only checks things work (short searches, few teams), but since Step 4b's sets it takes about an hour
(2026-11-19: 67 minutes, one calibration team 50 of them). --long is the gate: several hours on 8 pinned
workers. Keep the machine quiet, the arena's budgets are wall clock.
"""
import json
import time
from NeuralNetwork.arena import Agent, _battle_task, _map, core_cpus, mean_ci, summarize, wilson
from NeuralNetwork.scenarios import load_bench_set, load_contested_set
from SearchEngine.worth import D_REF, SAMPLES, ITERATIONS, worth
from Models.idx_const import WORTH_CAP
from benchmarks.baseline import _progress, _save_raw
from benchmarks import worth_positions

_SEED = 6_000_000
# (calibration teams per split, worth samples, worth iterations, arena scenarios, seeds each, seconds per
# decision, seeds per position and arm)
_PLANS = {
    "smoke": (1, 4, 50, 2, 1, 0.05, 1),
    "default": (1, 12, 500, 6, 1, 0.2, 4),
    "long": (4, SAMPLES, ITERATIONS, 40, 4, 0.5, 50),
}
NEAR_ZERO = 10  # a worth this low counts as "near 0" in the spread


def _plan(budget):
    return "smoke" if budget.smoke else "long" if budget.full_tables else "default"


def _worth_task(task):
    """Raw effects of a scenario's team: each member's weighted effect over the run, before D_REF"""
    key, scn, samples, iterations = task
    t0 = time.perf_counter()
    w, details = worth(scn["my_team"], scn["trainer"], scn["starter"], scn["player"], samples=samples,
                       iterations=iterations)
    del w
    raw = [(d["now"] + d["later"]) * D_REF / 100 for d in details]
    return key, {"raw": raw, "seconds": time.perf_counter() - t0}


def _teams(scenarios, per_split, min_size):
    """The first per_split scenarios of each split with at least min_size members"""
    out, count = {}, {}
    for sid, scn in scenarios.items():
        if len(scn["my_team"]) >= min_size and count.get(scn["split"], 0) < per_split:
            out[sid] = scn
            count[scn["split"]] = count.get(scn["split"], 0) + 1
    return out


def _scale(raw, d_ref):
    return [min(WORTH_CAP, round(100 * r / d_ref)) if d_ref > 0 else 100 for r in raw]


def _worth_lost(battles, worths):
    """Computed worth of the slots that died, per won battle"""
    lost = [sum(w for i, w in enumerate(worths[b["sid"]]) if b["dead_mask"] >> i & 1) for b in battles if b["win"]]
    return sum(lost) / len(lost) if lost else 0.0, lost


def run(report, budget):
    """Gate W1: calibration, then the arena"""
    report.heading("Gate W1: Pokemon worth (WORTH_PLAN.md Step 5)")
    plan = _plan(budget)
    per_split, samples, iterations, n_arena, seeds, seconds, position_seeds = _PLANS[plan]
    if plan == "long":
        print("Gate W1: several hours on every core. Keep the machine quiet.", flush=True)
    workers = min(8, len(core_cpus()))

    # ── calibration ──
    teams = _teams(load_bench_set()["cost_sample"], per_split, 2)
    warm = next(iter(teams.values()))
    tasks = [(sid, scn, samples, iterations) for sid, scn in teams.items()]
    calib = _map(_worth_task, tasks, workers, warm, _progress("worth, calibration"))
    raws = [r for v in calib.values() for r in v["raw"]]
    d_ref = sum(raws) / len(raws) if raws else 0.0
    scaled = sorted(w for v in calib.values() for w in _scale(v["raw"], d_ref))
    report.metric("worth/d_ref", d_ref)
    report.text(f"Calibration: {len(teams)} cost-sample teams ({per_split} per split, two members or more), "
                f"{len(raws)} members, {samples} sub-battles per fight at {iterations} iterations. "
                f"D_REF = mean raw effect = {d_ref:.4f} (placeholder was {D_REF}).")

    def quantile(q):
        return scaled[min(len(scaled) - 1, int(q * len(scaled)))] if scaled else 0
    rows = [("members", str(len(scaled))),
            ("at the cap (400)", f"{sum(w >= WORTH_CAP for w in scaled)}"),
            (f"near 0 (under {NEAR_ZERO})", f"{sum(w < NEAR_ZERO for w in scaled)}"),
            ("10% / 25% / 50% / 75% / 90%", " / ".join(str(quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9))),
            ("seconds per team (mean, max)",
             f"{sum(v['seconds'] for v in calib.values()) / len(calib):.0f}, "
             f"{max(v['seconds'] for v in calib.values()):.0f}")]
    report.table(("Spread at the measured D_REF", ""), rows)
    by_split = {}
    for sid, v in calib.items():
        by_split.setdefault(teams[sid]["split"], []).extend(_scale(v["raw"], d_ref))
    report.table(("Split", "members", "mean worth", "max"),
                 [(s, str(len(ws)), f"{sum(ws) / len(ws):.0f}", str(max(ws))) for s, ws in by_split.items()])

    # ── positions ──
    ace, fodder = quantile(0.9), quantile(0.25)
    agent = Agent(f"{seconds:g} s", seconds)
    played = worth_positions.play_all(ace, fodder, agent, position_seeds, workers, warm,
                                      _progress("positions"))
    report.text(f"Positions (benchmarks/worth_positions.py): {position_seeds} seed(s) per position and arm, "
                f"{seconds:g} s per decision. \"worths\": the ace at the spread's 90% ({ace}), the fodder at "
                f"its 25% ({fodder}). Right: the sacrifice loses the fodder with the worths; the risk hits "
                "the fodder with the worths and the ace at worth 100; the clean line loses no HP in either "
                "arm.")
    report.table(("Position", "arm", "battles", "win", "ace dead", "fodder dead", "ace hit", "fodder hit",
                  "right"), worth_positions.summary(played))
    report.metric("worth/position_ace", ace)
    report.metric("worth/position_fodder", fodder)

    # ── arena ──
    contested = _teams(load_contested_set()["roark"], n_arena, 3)
    tasks = [(sid, scn, samples, iterations) for sid, scn in contested.items()]
    arena_worth = _map(_worth_task, tasks, workers, warm, _progress("worth, arena teams"))
    worths = {sid: _scale(arena_worth[sid]["raw"], d_ref) for sid in contested}
    battle_tasks = []
    for k in range(seeds):
        for i, (sid, scn) in enumerate(contested.items()):
            seed = _SEED + 1000 * k + i
            # The set's own worths (sampler version 3) off: None is 100
            hundred = dict(scn, my_team=[dict(m, worth=None) for m in scn["my_team"]])
            battle_tasks.append(((sid, "worth 100", k), hundred, agent, seed))
            computed = dict(scn, my_team=[dict(m, worth=w) for m, w in zip(scn["my_team"], worths[sid])])
            battle_tasks.append(((sid, "computed", k), computed, agent, seed))
    results = _map(_battle_task, battle_tasks, workers, warm, _progress("arena"))
    arms = {}
    for (sid, arm, k), b in results.items():
        arms.setdefault(arm, []).append(dict(b, sid=sid, k=k))
    rows = []
    for arm in ("worth 100", "computed"):
        s = summarize(arms[arm])
        lost, _ = _worth_lost(arms[arm], worths)
        low, high = wilson(sum(b["win"] for b in arms[arm]), len(arms[arm]))
        rows.append((arm, str(s["n"]), f"{s['win']:.3f} ({low:.3f}-{high:.3f})", f"{s['deaths_per_win']:.2f}",
                     f"{lost:.0f}"))
        for key in ("win", "deaths_per_win"):
            report.metric(f"worth/{arm}/{key}", s[key])
        report.metric(f"worth/{arm}/worth_lost_per_win", lost)
    report.text(f"Arena: {len(contested)} contested Roark scenarios (three members or more), {seeds} seed(s) "
                f"each, {seconds:g} s per decision, {workers} pinned workers. Both arms on the same seeds. Worth "
                "lost per win uses the computed worths for both arms.")
    report.table(("Arm", "battles", "win (95% CI)", "deaths per win", "worth lost per win"), rows)
    by_key = {(b["sid"], b["k"]): {} for b in arms["worth 100"]}
    for arm in arms:
        for b in arms[arm]:
            by_key[(b["sid"], b["k"])][arm] = b
    win_diff = mean_ci([p["computed"]["win"] - p["worth 100"]["win"] for p in by_key.values()])

    def lost_of(b):
        return sum(w for i, w in enumerate(worths[b["sid"]]) if b["dead_mask"] >> i & 1)
    both_won = [p for p in by_key.values() if p["computed"]["win"] and p["worth 100"]["win"]]
    lost_diff = mean_ci([lost_of(p["computed"]) - lost_of(p["worth 100"]) for p in both_won])
    report.metric("worth/paired_win", win_diff[0])
    report.metric("worth/paired_lost", lost_diff[0])
    report.table(("Paired, computed - worth 100", "mean ± 95% CI", "pairs"), [
        ("win", f"{win_diff[0]:+.3f} ± {win_diff[1]:.3f}", str(len(by_key))),
        ("worth lost, both arms won", f"{lost_diff[0]:+.1f} ± {lost_diff[1]:.1f}", str(len(both_won))),
    ])
    _save_raw(report, {"gate": "worth", "d_ref": d_ref,
                       "calibration": {k: dict(v, split=teams[k]["split"]) for k, v in calib.items()},
                       "arena_worth": {k: {"raw": v["raw"], "worth": worths[k]} for k, v in arena_worth.items()},
                       "positions": [{"position": k[0], "arm": k[1], "seed_index": k[2], **v}
                                     for k, v in played.items()],
                       "battles": [{"scenario": k[0], "arm": k[1], "seed_index": k[2], **v}
                                   for k, v in results.items()]})
    print(json.dumps({"d_ref": d_ref}), flush=True)
