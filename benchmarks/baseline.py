"""NN_PLAN Step 2's whole-game baseline: today's rollouts in the arena (NeuralNetwork/arena.py), bench set.

Two parts. The Roark-split set (Stage A) at several seconds per decision, and the cost sample, a few
scenarios from every split, for what a late fight costs: decisions per battle, µs per iteration, how often
the stop rule fires. Each scenario also gets a 32-rollout estimate from its start, and a table shows how the
search did by that estimate, to check the "nearly decided" thresholds before the sampler drops anything.

The default run is a few minutes and only checks the numbers move sensibly. --long is the real baseline,
about 20 minutes on 8 pinned workers: keep the machine quiet, the budgets are wall clock.
"""
import json
import os
import time
from NeuralNetwork.arena import Agent, core_cpus, estimate_all, paired, play_all, summarize
from NeuralNetwork.scenarios import SPLITS, fight_name, is_boss, load_bench_set

_ROARK_SEED = 1_000_000
_COST_SEED = 2_000_000
# (Roark scenarios or None for all, its seconds per decision, cost sample per split or None, its seconds)
_PLANS = {
    "smoke": (4, (0.02,), 1, (0.02,)),
    "default": (48, (0.02, 0.1), 2, (0.1,)),
    "long": (None, (0.02, 0.1, 0.5, 2.0), None, (0.5, 2.0)),
}
# Rollout win share from the start, the buckets of the threshold check
_BUCKETS = ("0", "up to 0.1", "0.1-0.5", "0.5-0.9", "0.9 to under 1", "1")


def _bucket(share):
    if share == 0:
        return _BUCKETS[0]
    if share == 1:
        return _BUCKETS[5]
    for bucket, high in zip(_BUCKETS[1:4], (0.1, 0.5, 0.9)):
        if share <= high:
            return bucket
    return _BUCKETS[4]


def _agents(budgets):
    return [Agent(f"rollouts {s:g} s", s) for s in budgets]


def _first(scenarios, n):
    return scenarios if n is None else dict(list(scenarios.items())[:n])


def _per_split(cost, n):
    """The first n of each split's cost scenarios"""
    if n is None:
        return cost
    out = {}
    for split in SPLITS:
        names = [k for k in cost if k.startswith(f"cost-{split}-")][:n]
        out.update({k: cost[k] for k in names})
    return out


def _fight_group(trainer):
    """A boss fight by its name without the variant, everyone else together"""
    return fight_name(trainer) if is_boss(trainer) else "other trainers"


def _row(label, s):
    return (
        label, s["n"], f"{s['win'] * 100:.1f}% ({s['win_low'] * 100:.0f}-{s['win_high'] * 100:.0f})",
        f"{s['deaths_per_win']:.2f}", f"{s['worth_lost_per_win']:.0f}",
        f"{s['value']:.3f} ± {s['value_ci']:.3f}",
        f"{s['decisions']:.1f} / {s['searched']:.1f}", f"{s['it_per_decision']:,.0f}",
        f"{s['us_per_it']:.0f}", f"{s['stop_share'] * 100:.1f}%", f"{s['battle_s']:.1f}", s["capped"],
    )


_HEADERS = ("", "n", "Win (95% CI)", "Deaths/win", "Worth lost/win", "Value ± CI", "Decisions / searched",
            "It/decision", "µs/it", "Stop rule", "s/battle", "Capped")


def _progress(label):
    start = time.perf_counter()

    def show(done, total):
        if done == total or done % max(1, total // 20) == 0:
            print(f"  {label}: {done}/{total}, {time.perf_counter() - start:.0f} s", flush=True)
    return show


def _roark(report, scenarios, agents, workers):
    results = play_all(scenarios, agents, workers, _ROARK_SEED, _progress("Roark set"))
    ids = list(scenarios)
    rows = []
    for agent in agents:
        s = summarize([results[(i, agent.name)] for i in ids])
        rows.append(_row(agent.name, s))
        for key in ("win", "value", "deaths_per_win", "worth_lost_per_win", "us_per_it", "decisions_s"):
            report.metric(f"baseline/roark/{agent.name}/{key}", s[key])
    report.text(f"Roark-split bench set, {len(ids)} scenarios, every budget on the same ones and seeds. "
                "Value is evaluate_terminal's. Decisions are per battle, searched ones skip none.")
    report.table(_HEADERS, rows)

    top = agents[-1].name
    rows = []
    for agent in agents[:-1]:
        mean, half = paired(results, ids, agent.name, top)
        rows.append((agent.name, f"{mean:+.3f} ± {half:.3f}"))
    if rows:
        report.text(f"Paired value difference against {top}, same scenarios.")
        report.table(("Agent", "Value difference"), rows)

    groups = sorted({_fight_group(scenarios[i]["trainer"]) for i in ids})
    rows = []
    for group in groups:
        members = [i for i in ids if _fight_group(scenarios[i]["trainer"]) == group]
        cells = []
        for agent in agents:
            s = summarize([results[(i, agent.name)] for i in members])
            cells.append(f"{s['win'] * 100:.0f}% / {s['value']:.2f}")
        rows.append((group, len(members), *cells))
    report.text("By fight: win and mean value per budget.")
    report.table(("Fight", "n", *[a.name for a in agents]), rows)
    return results


def _cost(report, scenarios, agents, workers):
    results = play_all(scenarios, agents, workers, _COST_SEED, _progress("cost sample"))
    rows = []
    for split in SPLITS:
        ids = [k for k in scenarios if scenarios[k]["split"] == split]
        for agent in agents:
            s = summarize([results[(i, agent.name)] for i in ids])
            rows.append(_row(f"{split}, {agent.name}", s))
            for key in ("win", "value", "us_per_it", "battle_s", "searched", "stop_share"):
                report.metric(f"baseline/cost/{split}/{agent.name}/{key}", s[key])
    report.text(f"Cost sample, {len(scenarios)} scenarios over the splits (half against bosses).")
    report.table(_HEADERS, rows)

    rows = []
    for split in SPLITS:
        ids = [k for k in scenarios if scenarios[k]["split"] == split]
        cells = []
        for agent in agents:
            s = summarize([results[(i, agent.name)] for i in ids])
            cells.append(f"{3600 * workers / s['battle_s']:,.0f}" if s["battle_s"] else "-")
        rows.append((split, *cells))
    report.text(f"Battles per hour on {workers} pinned workers, from the mean seconds per battle. "
                "What Stage B's bench set and data generation get sized from.")
    report.table(("Split", *[a.name for a in agents]), rows)
    return results


def _thresholds(report, scenarios, estimates, results, agent):
    """Search outcome by the 32-rollout estimate, to set the nearly-decided thresholds"""
    rows = []
    for bucket in _BUCKETS:
        ids = [k for k in scenarios if (k, agent) in results and _bucket(estimates[k][0]) == bucket]
        if not ids:
            rows.append((bucket, 0, "-", "-", "-"))
            continue
        s = summarize([results[(i, agent)] for i in ids])
        rollout = sum(estimates[i][0] for i in ids) / len(ids)
        rows.append((
            bucket, len(ids), f"{rollout * 100:.0f}%", f"{s['win'] * 100:.1f}%", f"{s['value']:.3f}",
        ))
    report.text(f"Search ({agent}) by the 32-rollout win share from the start. Rollouts read low: a bucket "
                "the search wins almost always or never is one the sampler can drop.")
    report.table(("Rollout win share", "n", "Rollout mean", "Search win", "Search value"), rows)


def _save_raw(report, data):
    if report.results_dir is None:
        return
    folder = os.path.join(report.results_dir, "arena")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{report.stamp}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f)


def run(report, budget):
    """The Roark set at every budget, then the cost sample, then the threshold check"""
    report.heading("Baseline: today's rollouts in the arena")
    plan = "smoke" if budget.smoke else "long" if budget.full_tables else "default"
    n_roark, roark_s, n_cost, cost_s = _PLANS[plan]
    if plan == "long":
        print("The full baseline: about 20 minutes on every core. Keep the machine quiet.", flush=True)
    workers = min(8, len(core_cpus()))
    bench = load_bench_set()
    roark = _first(bench["roark"], n_roark)
    cost = _per_split(bench["cost_sample"], n_cost)
    report.text(f"{workers} pinned workers, wall-clock budgets per decision, most visited root action "
                "played, "
                "the backend's stop rule (30,000 visits on a finished path).")

    roark_agents, cost_agents = _agents(roark_s), _agents(cost_s)
    roark_results = _roark(report, roark, roark_agents, workers)
    report.save()
    cost_results = _cost(report, cost, cost_agents, workers)
    report.save()

    everything = {**roark, **cost}
    estimates = estimate_all(everything, workers, 3_000_000, _progress("rollout estimates"))
    _thresholds(report, roark, estimates, roark_results, roark_agents[-1].name)
    _thresholds(report, cost, estimates, cost_results, cost_agents[-1].name)
    _save_raw(report, {
        "battles": [
            {"scenario": k[0], "agent": k[1], **v}
            for k, v in (*roark_results.items(), *cost_results.items())
        ],
        "estimates": {k: list(v) for k, v in estimates.items()},
    })
