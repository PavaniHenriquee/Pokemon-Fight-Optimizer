"""NN_PLAN Step 8's improvement loop. A generation is a night of data from the current best network's
search, then candidates trained on a window of the data, checked, and kept only when they're better.

    python -m NeuralNetwork.loop                    one generation, about 9 hours
    python -m NeuralNetwork.loop --generations 2    two in a row
    python -m NeuralNetwork.loop --status           where the loop stands
    python -m NeuralNetwork.loop --redecide         the generations decided again on today's arena set
    python -m NeuralNetwork.loop --compare A B C    model A against B and C in the arena
    python -m NeuralNetwork.loop --compare A@2100 B A at 2,100 iterations per decision (equal time at other
                                                    widths, NN_PLAN 8g), cached apart
    python -m NeuralNetwork.loop --compare A@puct=0.3 A    A with another search setting (c=, root_c=, puct=
                                                    or even=, joined by commas, NN_PLAN 10b), cached apart

Generation k:
- data: make_data with the current best at the leaves, 1000 iterations, every split, --hours, into
  .nn_data/loop_gen<k>, seeds from LOOP_SEED + k * SEEDS_PER_GENERATION, so no two runs share a scenario.
- train: make_model train from scratch, loop_gen<k>, on the window: search_all_1000 while it's in, plus
  the newest generations up to WINDOW_STATES. From generation NOBASE_FROM on, while search_all_1000 is in,
  a second candidate loop_gen<k>_nobase trains without it and the arena picks between the two; once that
  one is picked, search_all_1000 is out for good.
- gate1: Gate 1 on search_all_1000's held-out set, reported but not gated (without search_all_1000 in the
  window its positions, played by rollout search, may drift).
- calibration: on loop_gen<k>'s held-out rows, positions the current best's search played, for the
  candidates and the current best.
- arena: the whole contested set at ARENA_ITERATIONS per decision, paired. Fixed iterations repeat exactly,
  so each model plays once and its battles are cached in .nn_data/loop/arena/. Since 2026-11-22 the set
  is the contested set plus contested_extra.json, 1,500 per split (arena_scenarios), and the cache is per
  scenario, so a model plays only the scenarios it hasn't.
- decide: the keep rule, then Gate 3 from generation 2 on (NN_PLAN Step 8, 8d).

State in .nn_data/loop/state.json, a report per generation in .nn_data/loop/gen<k>/report.md and a row in
docs/NN_MEASUREMENTS.md. A stage is recorded when it ends, so a stopped loop resumes at the stage it was in.
It holds the PC awake. Every check runs at fixed iterations, so the PC can be in use meanwhile.

The engine is compiled into the benchmarks' Numba cache like make_data, so the imports are inside the
functions.
"""
import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import sys
import time
import warnings
from Utils.jit_cache import use_cache
from Utils.keep_awake import keep_awake

_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "search_all_1000"          # Stage B's rollout-search data
FIRST_MODEL = "who_all"           # the best before generation 1
LOOP_SEED = 1_100_000_000         # past search_all_1000's seeds, measure_search_1000_who_all's too
SEEDS_PER_GENERATION = 10_000_000  # a night draws about 400k
WINDOW_STATES = 10_000_000        # (your call, 2026-11-21) the newest generations, about 10M states
NOBASE_FROM = 3                   # when the loop's own data is about search_all_1000's size
ARENA_ITERATIONS = 2500           # (your call, 2026-11-21) fixed iterations, equal time at equal widths
ARENA_SEED = 5_000_000            # benchmarks/gate2.py's contested seed
CAL_SLACK = 1.0                   # points of calibration error a kept candidate may lose
DEFAULT_HOURS = 7.0               # make_data's: a night
STAGES = ("data", "train", "gate1", "calibration", "arena", "decide")


def generation_seed(k):
    """Generation k's first scenario seed"""
    return LOOP_SEED + k * SEEDS_PER_GENERATION


def window(generations, base_in):
    """The data folders of a training run: BASE while it's in, and the newest generations until they hold
    WINDOW_STATES. generations: [(folder, states)], oldest first"""
    folders, total = [], 0
    for folder, states in reversed(generations):
        folders.insert(0, folder)
        total += states
        if total >= WINDOW_STATES:
            break
    return ([BASE] if base_in else []) + folders


def candidates(k, generations, base_in):
    """[(model name, data folders)] for generation k: the window, and from NOBASE_FROM on while BASE is in,
    the window without it"""
    out = [(f"loop_gen{k}", window(generations, base_in))]
    if base_in and k >= NOBASE_FROM:
        out.append((f"loop_gen{k}_nobase", window(generations, False)))
    return out


def _values(battles, ids, key="value"):
    return [float(battles[i][key]) for i in ids]


def compare(a, b, ids, key="value"):
    """Paired mean of a - b over the scenarios with its 95% CI half-width. a, b: {scenario: battle}"""
    from NeuralNetwork.arena import mean_ci
    return mean_ci([x - y for x, y in zip(_values(a, ids, key), _values(b, ids, key))])


def _stalls(battles, ids):
    from NeuralNetwork.arena import stalled
    return {i: {"stalled": float(stalled(battles[i]))} for i in ids}


def keep_rule(cand, best, cal_cand, cal_best, ids):
    """(keep, details): the candidate's paired value against the current best above 0, its stall share not
    significantly higher (95% CI), its calibration error at most CAL_SLACK points above the best's"""
    value = compare(cand, best, ids)
    stall = compare(_stalls(cand, ids), _stalls(best, ids), ids, "stalled")
    checks = {"value": value[0] > 0, "stalls": stall[0] - stall[1] <= 0,
              "calibration": cal_cand <= cal_best + CAL_SLACK}
    return all(checks.values()), {"value": value, "stalls": stall, "checks": checks}


def gate3(best, earlier, ids):
    """(go on, paired value of the best against the best of two generations before)"""
    diff = compare(best, earlier, ids)
    return diff[0] - diff[1] > 0, diff


# ─── state ──────────────────────────────────────────────────────────────────────

def _data_dir():
    from NeuralNetwork.datagen import DATA_DIR
    return DATA_DIR


def _loop_dir():
    return os.path.join(_data_dir(), "loop")


def load_state(loop_dir):
    """The loop's state, a fresh one before the first generation"""
    path = os.path.join(loop_dir, "state.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"best": FIRST_MODEL, "base_in": True, "stopped": None, "generations": []}


def save_state(loop_dir, state):
    """Written through a temporary file, so a killed loop leaves the last state whole"""
    os.makedirs(loop_dir, exist_ok=True)
    path = os.path.join(loop_dir, "state.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(path + ".tmp", path)


def best_after(state, k):
    """The best model after generation k (0: before the loop)"""
    for gen in state["generations"]:
        if gen["k"] == k and "best_after" in gen:
            return gen["best_after"]
    return FIRST_MODEL


def new_generation(state):
    """The next generation, played by the current best"""
    k = len(state["generations"]) + 1
    gen = {"k": k, "player": state["best"], "data": f"loop_gen{k}", "first_seed": generation_seed(k),
           "done": [], "started": dt.datetime.now().isoformat(timespec="seconds")}
    state["generations"].append(gen)
    return gen


def run_generation(state, gen, stages, loop_dir, log):
    """Runs gen's stages that haven't ended, in order, saving the state after each. stages: {name: fn(state,
    gen)}"""
    for name in STAGES:
        if name in gen["done"]:
            continue
        log(f"generation {gen['k']}: {name}")
        stages[name](state, gen)
        gen["done"].append(name)
        save_state(loop_dir, state)


# ─── stages ─────────────────────────────────────────────────────────────────────

def _call(args, log_path, log):
    log(f"  {' '.join(args)} > {log_path}")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(log_path, "a", encoding="utf-8") as f:
        code = subprocess.call([sys.executable, "-m", *args], stdout=f, stderr=subprocess.STDOUT, env=env,
                               cwd=_ROOT)
    if code:
        raise SystemExit(f"{args[0]} failed (exit {code}), see {log_path}")


def _shard_metas(folder):
    import numpy as np
    metas = []
    for path in glob.glob(os.path.join(folder, "*.npz")):
        with np.load(path, allow_pickle=False) as f:
            metas.append(json.loads(str(f["meta"])))
    return metas


def _weights(model):
    return os.path.join(_data_dir(), "models", model, "value.npz")


def arena_settings(spec):
    """{c, root_c, puct or even: value} of an arena entry MODEL@puct=0.3 (NN_PLAN 10b), {} for SearchEngine's
    own"""
    out = {}
    for part in spec.partition("@")[2].split(","):
        key, equals, value = part.partition("=")
        if equals:
            if key not in ("c", "root_c", "puct", "even"):
                raise ValueError(f"{spec}: {part!r} isn't c=, root_c=, puct= or even=")
            out[key] = float(value)
    return out


def arena_model(spec):
    """(model, iterations per decision) of an arena entry: a model name at ARENA_ITERATIONS, or MODEL@N at N,
    for a model whose widths make an iteration cost more (NN_PLAN 8g). The entry names its cache file"""
    model, _, rest = spec.partition("@")
    iterations = [part for part in rest.split(",") if part and "=" not in part]
    return model, int(iterations[0]) if iterations else ARENA_ITERATIONS


def arena_scenarios():
    """{id: scenario} of the arena in seed order: the contested set (Gate 2's 2,700), then the extra contested
    scenarios (contested_extra.json), each split by split. A scenario's seed is ARENA_SEED plus its place, so
    the contested set's battles keep the seeds they were first played with"""
    from NeuralNetwork.scenarios import SPLITS, load_contested_extra, load_contested_set
    out = {}
    for part in (load_contested_set(), load_contested_extra()):
        for split in SPLITS:
            out.update(part[split.lower()])
    return out


class Stages:
    """The loop's stages over the real data, models and arena"""

    def __init__(self, loop_dir, hours, workers, log):
        self.loop_dir, self.hours, self.workers, self.log = loop_dir, hours, workers, log

    def _gen_dir(self, gen):
        return os.path.join(self.loop_dir, f"gen{gen['k']}")

    def data(self, _state, gen):
        """make_data for what's left of the night (the shards' seconds over the workers), then counts the
        states"""
        folder = os.path.join(_data_dir(), gen["data"])
        metas = _shard_metas(folder)
        newest = max((os.path.getmtime(p) for p in glob.glob(os.path.join(folder, "*.npz"))), default=0)
        if time.time() - newest < 600:
            raise SystemExit(f"{folder} got a shard in the last 10 minutes: is make_data still writing it?")
        left = self.hours - sum(m["seconds"] for m in metas) / 3600 / self.workers
        if left > 0.05:
            _call(["NeuralNetwork.make_data", "search", "--split", "all", "--model", gen["player"],
                   "--first-seed", str(gen["first_seed"]), "--hours", f"{left:.3f}", "--workers",
                   str(self.workers), "--name", gen["data"]], os.path.join(self._gen_dir(gen), "data.log"),
                  self.log)
            metas = _shard_metas(folder)
        gen["states"] = sum(m["states"] for m in metas)
        gen["battles"] = sum(m["battles"] for m in metas)
        self.log(f"  {gen['states']:,} states, {gen['battles']:,} battles")

    def train(self, state, gen):
        """The candidates, each skipped when its model already exists"""
        done = [(g["data"], g["states"]) for g in state["generations"] if "states" in g]
        gen["candidates"] = []
        for name, folders in candidates(gen["k"], done, state["base_in"]):
            if not os.path.exists(os.path.join(_data_dir(), "models", name, "log.json")):
                _call(["NeuralNetwork.make_model", "train", "--data", *folders, "--name", name],
                      os.path.join(self._gen_dir(gen), f"train_{name}.log"), self.log)
            gen["candidates"].append({"name": name, "data": folders})

    def gate1(self, _state, gen):
        """Gate 1 on BASE's held-out set, a report per candidate"""
        from NeuralNetwork import gate, trainset
        from NeuralNetwork.inference import load_net
        paths = trainset.shard_paths([BASE])
        gate.rollout_baseline(paths, self.workers)
        for cand in gen["candidates"]:
            net, rows = gate.held_out_scored(paths, *load_net(_weights(cand["name"])))
            scores = gate.score_by_split(net, rows)
            path = os.path.join(self._gen_dir(gen), f"gate1_{cand['name']}.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(gate.report(scores, f"Gate 1: {cand['name']} on {BASE}"))
            cand["gate1"] = {"brier": scores["All"]["net_brier"],
                             "passes": [name for name, s in scores.items() if gate.passes(s)]}

    def calibration(self, _state, gen):
        """gate.onpolicy_calibration of the candidates and the player on the generation's held-out rows"""
        from NeuralNetwork import gate, trainset
        from NeuralNetwork.inference import load_net
        paths = trainset.shard_paths([gen["data"]])
        gen["calibration"] = {}
        for model in [c["name"] for c in gen["candidates"]] + [gen["player"]]:
            gen["calibration"][model] = gate.onpolicy_calibration(paths, *load_net(_weights(model)))

    def arena_battles(self, models):
        """{model: {scenario: battle}} on the whole arena set (arena_scenarios), playing only the battles not
        cached yet. Models missing the same scenarios play them together"""
        from NeuralNetwork.arena import Agent, core_cpus, play_all
        scenarios = arena_scenarios()
        seeds = {sid: ARENA_SEED + i for i, sid in enumerate(scenarios)}
        cache = os.path.join(self.loop_dir, "arena")
        out, todo = {}, {}
        for model in dict.fromkeys(models):
            path = os.path.join(cache, f"{model}.json")
            out[model] = {}
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    out[model] = json.load(f)["battles"]
            missing = tuple(sid for sid in scenarios if sid not in out[model])
            if missing:
                todo.setdefault(missing, []).append(model)
        for missing, group in todo.items():
            agents = [Agent(m, 0.0, "network", weights=_weights(arena_model(m)[0]),
                            iterations=arena_model(m)[1], **arena_settings(m)) for m in group]
            start = time.perf_counter()

            def progress(done, total, start=start):
                if done % 500 == 0 or done == total:
                    self.log(f"  arena {done}/{total}, {time.perf_counter() - start:.0f} s")

            results = play_all({sid: scenarios[sid] for sid in missing}, agents,
                               min(self.workers, len(core_cpus())), ARENA_SEED, progress, seeds)
            os.makedirs(cache, exist_ok=True)
            for model in group:
                out[model].update({sid: results[(sid, model)] for sid in missing})
                with open(os.path.join(cache, f"{model}.json"), "w", encoding="utf-8") as f:
                    json.dump({"iterations": arena_model(model)[1], "seed": ARENA_SEED, "battles": out[model]},
                              f)
        return {model: {sid: battles[sid] for sid in scenarios} for model, battles in out.items()}

    def arena(self, state, gen):
        """Plays the models decide compares that aren't cached yet"""
        models = [c["name"] for c in gen["candidates"]] + [gen["player"], FIRST_MODEL,
                                                           best_after(state, gen["k"] - 2)]
        self.arena_battles(models)

    def decide(self, state, gen):
        """Picks between the candidates, applies the keep rule and Gate 3, writes the reports"""
        from NeuralNetwork.arena import summarize
        cands = [c["name"] for c in gen["candidates"]]
        battles = self.arena_battles(cands + [gen["player"], FIRST_MODEL, best_after(state, gen["k"] - 2)])
        ids = sorted(battles[gen["player"]])
        chosen = cands[0]
        if len(cands) > 1:
            gen["pick"] = compare(battles[cands[1]], battles[cands[0]], ids)
            if gen["pick"][0] > 0:
                chosen = cands[1]
                state["base_in"] = False
        cal = gen["calibration"]
        keep, details = keep_rule(battles[chosen], battles[gen["player"]], cal[chosen]["error"],
                                  cal[gen["player"]]["error"], ids)
        gen |= {"chosen": chosen, "kept": keep, "rule": details, "scenarios": len(ids),
                "summary": {m: summarize(list(b.values())) for m, b in battles.items()}}
        if keep:
            state["best"] = chosen
        gen["best_after"] = state["best"]
        if gen["k"] >= 2:
            earlier = best_after(state, gen["k"] - 2)
            go_on, diff = (False, (0.0, 0.0)) if state["best"] == earlier else gate3(
                battles[state["best"]], battles[earlier], ids)
            gen["gate3"] = {"against": earlier, "diff": diff, "go_on": go_on}
            if not go_on:
                state["stopped"] = (f"Gate 3 after generation {gen['k']}: {state['best']} isn't ahead of "
                                    f"{earlier}")
        gen["ended"] = dt.datetime.now().isoformat(timespec="seconds")
        write_report(self._gen_dir(gen), state, gen)
        add_measurement(gen)
        self.log(f"  chosen {chosen}, kept: {keep}, best {state['best']}"
                 + (f", stopped: {state['stopped']}" if state["stopped"] else ""))


# ─── reports ────────────────────────────────────────────────────────────────────

def _pm(pair):
    return f"{pair[0]:+.3f} ± {pair[1]:.3f}"


def write_report(gen_dir, state, gen):
    """gen<k>/report.md: every model's arena numbers, the choice, Gate 3, the calibration tables"""
    lines = [f"# Loop generation {gen['k']}", "",
             f"Data `{gen['data']}`: {gen['states']:,} states, {gen['battles']:,} battles, played by "
             f"`{gen['player']}`. {gen['started']} to {gen['ended']}."
             + (f" Arena: {gen['scenarios']:,} scenarios." if "scenarios" in gen else ""), "",
             "| Model | Data | Win | Value | Deaths/win | Decisions | Stalled | Cal. error (loop data) "
             "| Gate 1 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    cands = {c["name"]: c for c in gen["candidates"]}
    for model, s in gen["summary"].items():
        cand = cands.get(model, {})
        data = ", ".join(cand.get("data", []))
        cal = gen["calibration"].get(model)
        cal_text = f"{cal['error']:.1f}" if cal else ""
        g1 = cand.get("gate1")
        g1_text = f"{len(g1['passes'])} of 10, Brier {g1['brier']:.4f}" if g1 else ""
        lines.append(f"| {model} | {data} | {100 * s['win']:.1f}% | {s['value']:.3f} "
                     f"| {s['deaths_per_win']:.2f} | {s['decisions']:.1f} | {100 * s['stalled']:.1f}% "
                     f"| {cal_text} | {g1_text} |")
    rule = gen["rule"]
    pick = f" (nobase minus with: {_pm(gen['pick'])})" if "pick" in gen else ""
    verdict = "Kept" if gen["kept"] else "Not kept"
    lines += ["", f"Chosen `{gen['chosen']}`{pick}, against `{gen['player']}`: value {_pm(rule['value'])}, "
                  f"stalled {_pm(rule['stalls'])}, checks {rule['checks']}. **{verdict}**, best now "
                  f"`{gen['best_after']}`."]
    if "gate3" in gen:
        g3 = gen["gate3"]
        lines.append(f"Gate 3 against `{g3['against']}`: {_pm(g3['diff'])}, "
                     f"{'go on' if g3['go_on'] else 'stop'}.")
    for model, cal in gen["calibration"].items():
        lines += ["", f"Calibration of `{model}` on `{gen['data']}`'s held-out rows ({cal['states']:,} "
                      f"states, {cal['battles']:,} battles), by decisions in a row that didn't hurt the foe:",
                  "",
                  "| Quiet run | States | Estimated win | Real win |", "| --- | --- | --- | --- |"]
        lines += [f"| {label} | {n:,} | {est:.1f}% | {real:.1f}% |" for label, n, est, real in cal["quiet"]]
    if state["stopped"]:
        lines += ["", f"Stopped: {state['stopped']}"]
    os.makedirs(gen_dir, exist_ok=True)
    with open(os.path.join(gen_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


_MEASUREMENTS = os.path.join(_ROOT, "docs", "NN_MEASUREMENTS.md")
_HEADER = ("\n## Step 8, the loop's generations\n\n`python -m NeuralNetwork.loop`, reports in "
           "`.nn_data/loop/gen<k>/report.md`. Arena: the whole contested set at 2,500 iterations per "
           "decision, paired against the generation's player. Stalled: battles with 10+ decisions in a row "
           "that didn't hurt the foe. Calibration error: points, on the generation's held-out rows.\n\n"
           "| Gen | Ended | Player | States | Chosen | Value vs player | Stalled (chosen / player) "
           "| Cal. error (chosen / player) | Kept | Gate 3 |\n"
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")


def _arena_header(scenarios):
    """The table of generations decided on the bigger arena set (arena_scenarios)"""
    return (f"\n## Step 8, the loop's generations on {scenarios:,} arena scenarios\n\n"
            "`python -m NeuralNetwork.loop`, reports in `.nn_data/loop/gen<k>/report.md`. Arena: the "
            "contested set and `contested_extra.json` at 2,500 iterations per decision, paired against the "
            "generation's player (`--redecide` rows: a generation decided again on this set). Stalled: "
            "battles with 10+ "
            "decisions in a row that didn't hurt the foe. Calibration error: points, on the generation's "
            "held-out rows.\n\n" + _HEADER.rsplit("\n\n", maxsplit=1)[-1])


def add_measurement(gen, path=None):
    """A row in docs/NN_MEASUREMENTS.md's table of generations for gen's arena size (the table is made on
    its first row)"""
    path = path or _MEASUREMENTS
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if gen.get("scenarios", 2700) != 2700:
        title, header = (f"## Step 8, the loop's generations on {gen['scenarios']:,} arena scenarios\n",
                         _arena_header(gen["scenarios"]))
    else:
        title, header = "## Step 8, the loop's generations\n", _HEADER
    s, cal = gen["summary"], gen["calibration"]
    c, p = gen["chosen"], gen["player"]
    g3 = gen.get("gate3")
    g3_text = f"{_pm(g3['diff'])} {'go on' if g3['go_on'] else 'stop'}" if g3 else ""
    row = (f"| {gen['k']} | {gen['ended'][:10]} | {p} | {gen['states'] / 1e6:.1f}M | {c} "
           f"| {_pm(gen['rule']['value'])} | {100 * s[c]['stalled']:.1f}% / {100 * s[p]['stalled']:.1f}% "
           f"| {cal[c]['error']:.1f} / {cal[p]['error']:.1f} | {'yes' if gen['kept'] else 'no'} "
           f"| {g3_text} |\n")
    if title not in text:
        text = text.rstrip("\n") + "\n" + header
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text + row)


# ─── command line ───────────────────────────────────────────────────────────────

_FIRST_KEYS = ("chosen", "kept", "rule", "pick", "gate3", "best_after", "summary", "ended", "scenarios")


def redecide(state, impl, loop_dir, log):
    """Decides every decided generation again, in order from the state before the loop, on today's arena
    set: for when it got more scenarios than the generations were decided on. A generation keeps its first
    decision as "first_decision" and its first report as report_first.md. Stops, with the loop stopped, at a
    generation whose data was played by a model that's no longer the best before it"""
    state |= {"best": FIRST_MODEL, "base_in": True, "stopped": None}
    for gen in state["generations"]:
        if "decide" not in gen["done"]:
            break
        if gen["player"] != state["best"]:
            state["stopped"] = (f"--redecide: generation {gen['k']}'s data was played by {gen['player']}, "
                                f"but the best before it is now {state['best']}")
            log(f"  {state['stopped']}")
            save_state(loop_dir, state)
            break
        if "first_decision" not in gen:
            gen["first_decision"] = {key: gen[key] for key in _FIRST_KEYS if key in gen}
            report = os.path.join(impl.loop_dir, f"gen{gen['k']}", "report.md")
            if os.path.exists(report):
                os.replace(report, os.path.join(os.path.dirname(report), "report_first.md"))
        for key in ("pick", "gate3"):
            gen.pop(key, None)
        log(f"generation {gen['k']}: decide again")
        impl.decide(state, gen)
        save_state(loop_dir, state)
        if state["stopped"]:
            break


def compare_models(impl, models, log):
    """The first model against each of the others on the arena set, playing what isn't cached"""
    from NeuralNetwork.arena import summarize
    battles = impl.arena_battles(models)
    ids = sorted(battles[models[0]])
    log(f"  {len(ids):,} scenarios")
    for model in models:
        s = summarize(list(battles[model].values()))
        log(f"  {model}: win {100 * s['win']:.1f}%, value {s['value']:.3f}, decisions {s['decisions']:.1f}, "
            f"stalled {100 * s['stalled']:.1f}%")
    for other in models[1:]:
        value = compare(battles[models[0]], battles[other], ids)
        stall = compare(_stalls(battles[models[0]], ids), _stalls(battles[other], ids), ids, "stalled")
        log(f"  {models[0]} minus {other}: value {_pm(value)}, stalled {_pm(stall)}")


def main():
    """Runs generations until --generations of them ended or Gate 3 stops the loop"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--generations", type=int, default=1)
    parser.add_argument("--hours", type=float, default=DEFAULT_HOURS, help="a generation's data")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--redecide", action="store_true",
                        help="decide the generations again on today's arena set (redecide)")
    parser.add_argument("--compare", nargs="+", metavar="MODEL",
                        help="the first model against each of the others in the arena (MODEL@N: N "
                             "iterations per decision, MODEL@puct=0.3: another search setting)")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"
    use_cache("benchmarks", _CACHE_DIRS)
    loop_dir = _loop_dir()
    state = load_state(loop_dir)
    if args.status:
        print(json.dumps({k: v for k, v in state.items() if k != "generations"}, indent=1))
        for gen in state["generations"]:
            print(f"generation {gen['k']}: player {gen['player']}, done {gen['done']}"
                  + (f", kept {gen['kept']}" if "kept" in gen else ""))
        return
    keep_awake()
    os.makedirs(loop_dir, exist_ok=True)

    def log(msg):
        line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(os.path.join(loop_dir, "loop.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    impl = Stages(loop_dir, args.hours, args.workers, log)
    if args.compare:
        log(f"compare {' '.join(args.compare)}")
        compare_models(impl, args.compare, log)
        return
    if args.redecide:
        redecide(state, impl, loop_dir, log)
        log(f"Best: {state['best']}" + (f", stopped: {state['stopped']}" if state["stopped"] else ""))
        return
    stages = {name: getattr(impl, name) for name in STAGES}
    for _ in range(args.generations):
        if state["stopped"]:
            log(f"The loop has stopped: {state['stopped']}")
            break
        gens = state["generations"]
        gen = gens[-1] if gens and "decide" not in gens[-1]["done"] else new_generation(state)
        save_state(loop_dir, state)
        run_generation(state, gen, stages, loop_dir, log)
    log(f"Best: {state['best']}")


if __name__ == "__main__":
    main()
