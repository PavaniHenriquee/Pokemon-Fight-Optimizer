# Pokemon worth

Finished: Steps 1 to 6 landed 2026-11-16 to 2026-11-19, Step 7 (the network's who head) with the network on 2026-11-20, and worth computed with the network on 2026-11-25. This file is what holds now and how to redo the expensive parts. The rest is only for looking things up:

- `docs/WORTH_LOG.md`: the plan as it stood, every step's notes and numbers. What the code cites as "WORTH_PLAN.md Step 4b" or "decision 5" is there.
- `docs/WORTH_TABLE.md`: Gate W1's 141 members with their worths and where each came from.
- What isn't done is in `KNOWN_GAPS.md` (search it for "Worth").

## What worth is

- Each of my Pokemon has a worth, the price of its death for the search: `Pok.WORTH` in the battle state, an integer, 100 an average Pokemon (`DEFAULT_WORTH`), at most 400 (`WORTH_CAP`). The foe's is 0, and the engine never writes it.
- A win with dead Pokemon D is `max(0.05, 1 - cost(D) - turn penalty)`, with `cost(D) = 0.10 · [D not empty] + Σ 0.33 · w / 100` (`evaluate_terminal`). At worth 100: one death 0.57, two 0.24, three or more the 0.05 floor. A loss is 0.
- So an ace can cost more than several fodder deaths: a 10% chance of losing a worth-243 ace (0.088) outweighs a 30% chance of losing a worth-20 one (0.048).
- `dead` stays a count (`_backprop`, the UI, the benchmarks). Only the value sees worth.
- The network prices deaths the same way at run time: its 7 classes say how many die, its who head which ones, so the death prices can change without retraining. Worth is also one of its inputs.

## How the app computes it

- **Which fights:** the selected trainer, the rest of its split's bosses and its 3 strongest regulars, then every later split's bosses, with the rival variant of this run's starter and player (48 fights from Roark for a Chimchar / Male run). Gym Leaders and the Champion weigh 3, the rest 1.
- **Each fight:** 60 sub-battles of three of mine against three of the foe's, each a 50-iteration search with the app's value network at the leaves (`NET_ITERATIONS`, UCB, no policy). A member's effect is the mean value of the sub-battles it's in less the mean of those it sits out. Its worth is `100 · Σ weight · max(0, effect) / Σ weight / D_REF_NET`, rounded and capped at 400, with `D_REF_NET` 0.0352 (`SearchEngine/worth.py`).
- **The old way**, `worth` without `net`, is still there for the benchmarks and Gate W1: 3,000-iteration rollout searches, judged sets and `D_REF` 0.0290, 11 to 41 minutes a party.
- **Later splits** play the party as it will be: raised to the split's level cap, every evolution possible by then, and the best set the member can have: the best entry of its row in `DataBase/SetTable.json` whose moves it can learn and whose item the run has, taken as it is (`sets.table_set`). With none, its projected moves.
- The tooltip splits a worth into "this split" and "later", and shows the two best partners (pair effects from the same sub-battles).
- **When:** by itself 1.5 s after the party, trainer, starter or player changes (the starter and player come from the Tracker), and again after a search. A search stops it. A worth typed by hand stays until it's cleared, and it's never saved to `box.json`. Without the network it isn't computed: every member counts as 100 and a toast says why (your call, 2026-11-25).
- **Cost:** about 13 s the first time for a party of six from Roark on the 7800X3D (2026-11-25; 5.7 s a team on average over Gate W1's 36 teams), about 1 s from the cache. Sub-battles are cached in `worth_cache.json` next to the box, keyed with the network's file name, so a new network starts afresh by itself.

## After an engine or search change

| What changed | What to do | Time |
| --- | --- | --- |
| A bug in something rare | Nothing | – |
| Anything that changes how battles go (the engine broadly, the search, the death cost) | Bump `CACHE_VERSION` in `SearchEngine/worth.py`. That's also every installed app's cache, which sits in `%APPDATA%\Nuzlocke Optimizer` | the next Compute is cold, about 13 s |
| The same, and you want the sets right too | Rebuild the set table from nothing (below) | about 20 h on 8 workers |
| The death cost's formula | Measure `D_REF_NET` again: `python -m benchmarks.worth_net agree --arms net50-table`, then set its D_REF column in `worth.py` | about a minute |
| A new network (a retrain) | The same command with `--weights NeuralNetwork/data/<name>.npz`. `docs/NN_PLAN.md`'s Shipping has it | about a minute |

**Rebuilding the set table.** Move `DataBase/SetTable.json` and `benchmarks/results/set_trials.jsonl` aside, then run `python -m SearchEngine.set_table`. It resumes when run again, the slowest rows first. `--redo` is for a change of the search's rules only: it replays every judgment from the trial log, so after an engine change it would give the old scores back. The app takes a row's best set as it is, so the table is what decides a later split's sets. The network's data reads the table too (60% of its teams carry a table set), but a new table doesn't need new data.

## What's known, so it isn't tested again

- **Gate W1 (2026-11-19), passed.** In the sacrifice, risk and clean-line positions the search with worths was right 50 times in 50 each. In the arena it won 0.944 against 0.925 at worth 100 (+0.019 ± 0.041, not lower), and the worth lost per win fell from 82 to 43: more deaths, but of cheaper Pokemon.
- **With the network** (2026-11-21, 10 s per decision against rollouts): worth lost per win 55 to 32.
- **Worth with the network (2026-11-25), no gate (your call).** Against sub-battles played out, a member's effect from a 50-iteration network search matched them better than the old rollout searches (Pearson 0.73 against 0.66, best member 15 of 20 against 14), as well as 200 iterations; the network's single read without a search picked the best member 11 times in 20. Taking sets straight from the table didn't move the worths. Against the old worths: Spearman 0.75 (`docs/WORTH_LOG.md`).
- **The spread** over 141 members, the rollout way: 3 / 20 / 70 / 146 / 243 at 10 / 25 / 50 / 75 / 90%. The Champion split's bench teams read about 2, since every sub-battle is lost and no member changes that. With the network, 10 / 33 / 90 / 146 / 248 outside the Champion split (13 / 36 / 93 / 158 / 251 the rollout way), and the Champion split's members read more.
- **Replaced, so not again:** rollouts as the estimator (from a boss's start a party at the cap loses nearly every rollout, so every boss read 0), a full 6v6 search per fight (right, but about 35 minutes for the run), the newest level-up moves as a later split's set (it took Earthquake away from Garchomp: 37 against 209 with it), a fixed 0.33 step for any death (an ace could cost at most 2.9 fodder), and in the app rollout searches with judged sets (tens of minutes for a new party).
- **The set table:** 3,135 rows (species, ability, split). A fresh build took 19.3 h on 8 workers (154 CPU-hours), the last rule change's redo about 4 h.

## Rules that still hold

- Worth is computed by the app, with a manual override. It's measured on the rest of the run, not on the fight at hand, and it counts what a Pokemon will become.
- Worth keeps its real size: it isn't scaled to the party's best, so a team of fodder gets low worths.
- Sets never get what leaves a battle to luck: evasion (Double Team, Minimize, Bright Powder, Lax Incense), the foe's accuracy (Sand Attack, Smokescreen, Flash, Kinesis), one-hit KOs, Quick Claw and Focus Band. Confusion, Attract and low-accuracy sleep stay.
- A Choice set has no status move, and a set has as many moves as it can, up to four.
- The network's data draws each scenario's worths from Gate W1's spread (`NeuralNetwork/data/worth_spread.json`), since computing them costs far more than the battle.

## Open (your call)

- How many regulars per split count (3) and the cap (400).
- Whether far splits should count less. With no discount the late game has the most bosses, so it carries most of the worth.
- What a branching line (Eevee, Ralts) should be projected as. Today it stays unevolved unless it's past the branch.
- Whether the worth lost, or each Pokemon's share of the deaths, should show in Analyze.
- Gate W1 with the network's worths (positions and arena, about 3.5 h). Skipped 2026-11-25; `worth_gate.py` would need to pass the network.
- A row entry whose item the run lacks could still give its moves without the item; today the member keeps its projected moves.
- A line for this file in `CLAUDE.md`'s notes list.

## Noticed, not changed

- `propagate_stable_values` (`SearchEngine/my_mcts.py`) has its own `0.1 * avg_dead`. Only the command line `mcts()` print uses it.
