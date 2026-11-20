"""NN_PLAN Step 7's Gate 2: search with the value network against today's rollouts in the arena, Roark split
(Stage A), equal wall clock per decision.

Two sections. gate2 plays the bench set: rollouts also run at longer budgets, and the speed multiple is how
much more time they need to reach the network's mean value (interpolated in log time between measured
budgets), plus a ROOT_C arm for Step 1a's result that a smaller ROOT_C is better at about 200 iterations per
decision. gate2c plays the contested set (NeuralNetwork/data/contested_set.json: 32 rollouts win above 0 and at
most half), where the evaluator can change the outcome. Both report the paired difference by that 32-rollout
win share.

Every arm plays the same scenarios with the same seeds, so differences are paired. The default runs are a few
minutes and only check things work and move sensibly. --long is the gate: about 25 minutes for gate2 and 12 for
gate2c on 8 pinned workers. Keep the machine quiet, the budgets are wall clock.
"""
import math
import os
from NeuralNetwork.arena import Agent, core_cpus, estimate_all, paired, play_all, summarize
from NeuralNetwork.datagen import DATA_DIR
from NeuralNetwork.scenarios import load_bench_set, load_contested_set
from benchmarks.baseline import _HEADERS, _fight_group, _first, _progress, _row, _save_raw

MODEL = "lam100_e6_s0"  # Gate 1 Stage A's model
_SEED = 4_000_000
_CONTESTED_SEED = 5_000_000
_ESTIMATE_SEED = 3_000_000  # the baseline's, so the bench set's estimates repeat its numbers
_ROOT_C = 0.3
# (scenarios or None for all, network budgets, extra rollout budgets, budgets with the ROOT_C arm)
_PLANS = {
    "smoke": (4, (0.02,), (), ()),
    "default": (48, (0.02, 0.1), (0.5,), (0.02,)),
    "long": (None, (0.02, 0.1, 0.5), (2.5,), (0.02, 0.1)),
}
_CONTESTED_PLANS = {
    "smoke": (4, (0.02,)),
    "default": (48, (0.1,)),
    "long": (None, (0.1, 0.5)),
}
# 32-rollout win share from the start
_DIFFICULTY = ("0", "up to 0.1", "0.1-0.5", "over 0.5")


def _difficulty(share):
    if share == 0:
        return _DIFFICULTY[0]
    if share <= 0.1:
        return _DIFFICULTY[1]
    return _DIFFICULTY[2] if share <= 0.5 else _DIFFICULTY[3]


def _weights():
    path = os.path.join(DATA_DIR, "models", MODEL, "value.npz")
    if not os.path.isfile(path):
        raise SystemExit(f"No weights at {path}: python -m NeuralNetwork.make_model train first")
    return path


def _plan(budget):
    return "smoke" if budget.smoke else "long" if budget.full_tables else "default"


def _agents(net_s, extra_s, root_c_s, weights):
    rollouts = [Agent(f"rollouts {s:g} s", s) for s in sorted(set(net_s) | set(extra_s))]
    nets = [Agent(f"network {s:g} s", s, "network", weights=weights) for s in net_s]
    root_c = [Agent(f"network {s:g} s, ROOT_C {_ROOT_C:g}", s, "network", root_c=_ROOT_C, weights=weights)
              for s in root_c_s]
    return rollouts, nets, root_c


def _multiple(value, curve):
    """Rollout time to reach value over its own time, from (seconds, mean value) sorted by seconds. A
    string: '<' or '>' when outside the measured range"""
    for (s0, v0), (s1, v1) in zip(curve, curve[1:]):
        if v0 <= value <= v1 and v1 > v0:
            share = (value - v0) / (v1 - v0)
            return math.exp(math.log(s0) + share * (math.log(s1) - math.log(s0)))
    if curve and value <= curve[0][1]:
        return f"<= {curve[0][0]:g} s"
    return f"> {curve[-1][0]:g} s"


def _arms_table(report, results, ids, agents, prefix):
    rows = []
    for agent in agents:
        s = summarize([results[(i, agent.name)] for i in ids])
        rows.append(_row(agent.name, s))
        for key in ("win", "value", "deaths_per_win", "worth_lost_per_win", "us_per_it", "it_per_decision"):
            report.metric(f"{prefix}/{agent.name}/{key}", s[key])
    report.table(_HEADERS, rows)


def _paired_table(report, results, ids, rollouts, arms, prefix):
    curve = [(a.seconds, summarize([results[(i, a.name)] for i in ids])["value"]) for a in rollouts]
    rows = []
    for agent in arms:
        mean, half = paired(results, ids, agent.name, f"rollouts {agent.seconds:g} s")
        value = summarize([results[(i, agent.name)] for i in ids])["value"]
        reach = _multiple(value, curve)
        multiple = f"{reach / agent.seconds:.1f}x" if isinstance(reach, float) else reach
        report.metric(f"{prefix}/{agent.name}/paired", mean)
        rows.append((agent.name, f"{mean:+.3f} ± {half:.3f}", "pass" if mean - half > 0 else "fail",
                     multiple))
    report.text("Paired value difference against rollouts at the same budget (pass: the 95% CI is above 0), "
                "and the speed multiple: rollout time to reach the arm's mean value over the arm's time "
                "(unreliable where the rollout curve is flat).")
    report.table(("Arm", "Value difference", "Gate 2", "Speed multiple"), rows)


def _difficulty_table(report, results, ids, estimates, arms):
    """The paired difference per arm by the scenario's 32-rollout win share"""
    rows = []
    for bucket in _DIFFICULTY:
        members = [i for i in ids if _difficulty(estimates[i][0]) == bucket]
        if not members:
            continue
        cells = []
        for agent in arms:
            mean, half = paired(results, members, agent.name, f"rollouts {agent.seconds:g} s")
            cells.append(f"{mean:+.3f} ± {half:.3f}")
        rows.append((bucket, len(members), *cells))
    report.text("Paired value difference against rollouts at the same budget, by the 32-rollout win share from "
                "the start (independent seeds).")
    report.table(("Rollout win share", "n", *[a.name for a in arms]), rows)


def _fight_table(report, results, ids, scenarios, agents):
    groups = sorted({_fight_group(scenarios[i]["trainer"]) for i in ids})
    rows = []
    for group in groups:
        members = [i for i in ids if _fight_group(scenarios[i]["trainer"]) == group]
        cells = []
        for agent in agents:
            s = summarize([results[(i, agent.name)] for i in members])
            cells.append(f"{s['win'] * 100:.0f}% / {s['value']:.2f}")
        rows.append((group, len(members), *cells))
    report.text("By fight: win and mean value per arm.")
    report.table(("Fight", "n", *[a.name for a in agents]), rows)


def run(report, budget):
    """The bench set: every arm, the paired differences and speed multiple, by difficulty, by fight"""
    report.heading(f"Gate 2: the value network ({MODEL}) against rollouts, bench set")
    plan = _plan(budget)
    n, net_s, extra_s, root_c_s = _PLANS[plan]
    if plan == "long":
        print("Gate 2: about 25 minutes on every core. Keep the machine quiet.", flush=True)
    workers = min(8, len(core_cpus()))
    scenarios = _first(load_bench_set()["roark"], n)
    ids = list(scenarios)
    rollouts, nets, root_c = _agents(net_s, extra_s, root_c_s, _weights())
    agents = rollouts + nets + root_c
    report.text(f"{len(ids)} Roark-split bench scenarios, {workers} pinned workers, wall-clock budgets per "
                "decision, the backend's stop rule. Every arm on the same scenarios and seeds.")
    results = play_all(scenarios, agents, workers, _SEED, _progress("Gate 2"))
    estimates = estimate_all(scenarios, workers, _ESTIMATE_SEED, _progress("rollout estimates"))

    _arms_table(report, results, ids, agents, "gate2")
    _paired_table(report, results, ids, rollouts, nets + root_c, "gate2")
    _difficulty_table(report, results, ids, estimates, nets + root_c)
    _fight_table(report, results, ids, scenarios, agents)
    _save_raw(report, {"model": MODEL, "battles": [
        {"scenario": k[0], "agent": k[1], **v} for k, v in results.items()
    ], "estimates": {k: list(v) for k, v in estimates.items()}})


def run_contested(report, budget):
    """The contested set: network against rollouts at the same budgets"""
    report.heading(f"Gate 2: the value network ({MODEL}) against rollouts, contested set")
    plan = _plan(budget)
    n, net_s = _CONTESTED_PLANS[plan]
    if plan == "long":
        print("Gate 2, contested: about 12 minutes on every core. Keep the machine quiet.", flush=True)
    workers = min(8, len(core_cpus()))
    contested = load_contested_set()
    scenarios = _first(contested["roark"], n)
    ids = list(scenarios)
    rollouts, nets, _ = _agents(net_s, (), (), _weights())
    agents = rollouts + nets
    report.text(f"{len(ids)} contested Roark-split scenarios (32 rollouts win above 0 and at most half), "
                f"{workers} pinned workers, wall-clock budgets per decision, the backend's stop rule. Every arm "
                "on the same scenarios and seeds.")
    results = play_all(scenarios, agents, workers, _CONTESTED_SEED, _progress("Gate 2 contested"))

    _arms_table(report, results, ids, agents, "gate2c")
    _paired_table(report, results, ids, rollouts, nets, "gate2c")
    _difficulty_table(report, results, ids, contested["estimates"], nets)
    _fight_table(report, results, ids, scenarios, agents)
    _save_raw(report, {"model": MODEL, "set": "contested", "battles": [
        {"scenario": k[0], "agent": k[1], **v} for k, v in results.items()
    ]})
