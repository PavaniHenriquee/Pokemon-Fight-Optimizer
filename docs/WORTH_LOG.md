# Pokemon worth: log

The plan as it stood in `WORTH_PLAN.md` until 2026-11-25, its text unchanged and one heading level down. What the code cites as "WORTH_PLAN.md Step N" or "decision N" is here. Where it says what's next, what's pending or not decided yet, it's out of date: `docs/WORTH_PLAN.md` is the current one. Step 7's network work is also in `docs/NN_LOG.md` and `docs/NN_MEASUREMENTS.md`. The last section, "Worth with the network", is new since (2026-11-25).

## Implementation plan

Plan written 2026-11-16, revised the same day (worth in the battle state, real magnitudes). Goal: give each of
my Pokemon a **worth**, so the search knows how much each death costs: which one to sacrifice when one is
forced, and whether a risk of losing this one is worth taking.

### How to use this file across sessions

- Start a session with: "Read `WORTH_PLAN.md` and `CLAUDE.md`, then do Step N."
- Steps run in order. Each starts with a short note of what will change and waits for your OK (CLAUDE.md), and
  ends with `pytest`, plus `pytest -m jit` when njit code changed.
- When a step lands, tick its box and replace its text with two or three lines: what landed and what a later
  step must know. Anything noticed but not fixed goes in `KNOWN_GAPS.md`.
- A _gate_ is a measured check. Write the result and wait for your call.
- Before working in an area, read its notes file: `docs/ENGINE_NOTES.md` (engine, search),
  `docs/TESTING_NOTES.md` (golden snapshots), `docs/APP_NOTES.md` (backend, frontend), `NN_PLAN.md` (Steps 6
  and 7).
- **(your call, 2026-11-16) Until a step of this plan starts, only this file is edited.** Other files have an
  open change on the other computer. What they need is listed under "Pending edits to other files", and is
  made when the step that causes it is worked through.
- Measurements (Step 5's calibration and gate, any timing) run on the home PC only, like `NN_PLAN.md`'s. On the
  i5-8400, write "needs benchmark" with what to run.

| Step | Topic                                                  | Status |
| ---- | ------------------------------------------------------ | ------ |
| 0    | This file                                              | [x]    |
| 1    | `Pok.WORTH` slot and the weighted death cost           | [x]    |
| 2    | Manual worth in Setup and the API                      | [x]    |
| 3    | Fight list and party projection                        | [x]    |
| 4    | Worth estimator, `/worth` endpoint, Compute button     | [x]    |
| 4b   | Sets by split: TrainerDB packages, judged by search    | [x]    |
| 5    | Calibration, risk positions and arena (Gate W1)        | [x]    |
| 6    | Data generation: worth drawn, `dead_mask` in shards    | [x]    |
| 7    | Network: worth as input, per-slot death outputs        | [ ]    |

**(your call, 2026-11-16) Steps 1 to 6 land before `NN_PLAN.md`'s Stage B data is generated.** Worth changes
how the search plays (two deaths can beat one), so data made without it teaches the network the old values.
Stage A's Roark data stays the proof of concept it already is.

### The problem

`evaluate_terminal` (`SearchEngine/mcts_eval.py`) only counts deaths: a clean win is 1.0, a win with one death
0.57, each further death -0.10, a loss 0. Losing the team's ace scores the same as losing its weakest member
(`KNOWN_GAPS.md`, Search; `docs/NN_LOG.md`, Step 1a's notes). So the search can't pick the right sacrifice, and
it can't tell a risk to the ace from a risk to fodder.

### Design decisions

1. **(your call) Worth is computed by the app, with a manual override.**
2. **(your call) It is measured on the rest of the run,** against bosses and some regular trainers.
3. **(your call) Worth lives in the battle state,** as a new `Pok.WORTH` slot in each Pokemon block.
   - It travels with the state, so no caller of `rollout_arr` or `evaluate_terminal` changes.
   - The network can read it as an input.
   - The array is `int32`, so worth is an integer: **100 is today's price of a death.** A foe's slot is 0 and
     unused. The engine never writes the slot.
   - The layout changes, so `layout_hash` refuses every existing shard (`search_roark_1000` included). The
     network's data has to be generated again after Step 1.
4. **(your call) Worth keeps its real size, and an ace can cost more than two fodder deaths.** It isn't
   normalized to the party's best. A 10% chance of losing the ace can outweigh a 30% chance of losing fodder.
5. **(replaced 2026-11-19, your call: the new cost is below)** **(your call) The step for the first death stays
   fixed.** Any death is a big loss, so even fodder is worth keeping alive. The cost is

   `cost(D) = 0.33 · [D not empty] + Σ_{i in D} 0.10 · w_i / 100`

   and `win value = max(0.05, 1 - cost(D) - turn penalty)`.
   - The 0.33 is the fixed step: every win with a death is at least that far below a clean win.
   - Worth 100 for everyone gives exactly today's `0.67 - 0.1 · dead`, so the default changes nothing: the same
     seeded tree and comparable benchmarks.
   - The 0.05 floor keeps any win above a loss, whatever the worths.
   - The loss, the turn penalty and the unfinished-battle heuristic don't change.

   **Since 2026-11-19 (your call, Step 5): a death costs its own worth, after a small fixed step.** Under the
   cost above decision 4 couldn't hold: a worth-0 death cost the 0.33 step and the floor caps a death at 0.95,
   so an ace cost at most 2.9 fodder, and "10% against 30%" needs more than 3. Now

   `cost(D) = 0.10 · [D not empty] + Σ_{i in D} 0.33 · w_i / 100`

   with the same floor, loss, turn penalty and unfinished-battle heuristic.
   - One death at worth 100 still costs 0.43 (a win of 0.57). Two cost 0.76 (0.24, was 0.47); three or more
     reach the 0.05 floor (was 0.37 and down). So the default search changed for wins with two deaths or more.
   - The calibration's 90% (235) costs 0.88 and its 25% (18) 0.16: a 10% chance of losing that ace (0.088)
     outweighs a 30% chance of losing that fodder (0.048).
   - Still a fixed step plus a plain sum, so Step 7's per-Pokemon head works the same.
   - A win where a 235 ace dies (about 0.12) scores below what a depth-capped unfinished battle can (up to 0.35).
6. **`dead` stays a count** for `_backprop`, `dead_avg`, the UI and the benchmarks. Only `value` sees worth.

The rest are proposals until you OK them.

7. **(replaced 2026-11-16 by Step 4's sampled 3v3 effects)** **Computed worth is how much the rest of the run suffers without that Pokemon.** For each fight F and member
   i, `drop_i(F) = V(party, F) - V(party without i, F)`. V is the mean `evaluate_terminal` value, at worth 100
   for everyone, of R rollouts from the start of the battle. Then `d_i = Σ_F weight_F · max(0, drop_i(F)) /
   Σ_F weight_F`, and `w_i = round(100 · d_i / D_REF)`, capped at 400.
   - `D_REF` is one fixed number, the drop that counts as an average Pokemon. Step 5 measures it on the bench
     set. It is a constant, not the party's mean, so a team of six fodder gets six low worths.
   - The measure uses value rather than win rate, so a strong team that wins everything still shows which
     member prevents deaths.
8. **(changed 2026-11-16, see Step 4: from the trainer on, regulars in its split only)** **Fight list: the rest of the run.** Every boss (`scenarios.is_boss`) from the selected trainer's split up
   to the Champion, plus K regular trainers per split (default 3: the highest `scenarios.top_level`, ties broken
   by team size). Only the rival variants for this run's starter and player (`scenarios.trainers_of`). Gym
   Leaders and the Champion weigh `scenarios.LEADER_WEIGHT` (3) and other fights 1. There is no discount for
   far splits: it would shrink exactly the fights where a late evolution pays off (decision 9).
9. **(your call) Worth counts what a Pokemon will become.** A Gible is worth little in a fight today, a
   Garchomp a lot, so each later split's fights are played with the party as it would be by then:
   - **Level:** raised to that split's level cap (`scenarios.SPLIT_TOP`), never lowered.
   - **Evolution:** every evolution that can have happened by that level and split is taken
     (`scenarios.evolution_works`: level, stone or held item the split reaches, move known, friendship, place).
     No RNG, unlike `scenarios.evolve`. A line that branches (Eevee, Ralts) stays unevolved in version 1 unless
     it is already past the branch.
   - **Moves:** the current four, with level-up moves the projected species learns after the current level
     (`scenarios.knows_by`) pushing out the oldest, so a Garchomp doesn't fight with a Gible's moves. TMs and
     tutors aren't guessed.
   - Ability, item, IVs and nature stay, at full HP. A changed ability slot follows the species.
   - The current split uses the party as it is. New catches aren't modelled, so worth is relative to the
     current six.
   - Setup's tooltip shows the worth split into "this split" and "later", so a Pokemon that is all future
     value is visible as one.
10. **(replaced 2026-11-16: short searches of sub-battles, see Step 4)** **Rollouts estimate it,** at R = 1000 per fight and variant. Estimated cost (not measured): about 60
    fights × 7 variants × 1000 × 30-95 µs, so 15-40 s in the background with progress. There is no network to
    use yet, since this lands before Stage B. Once the network passes Stage B's Gate 2 (`NN_PLAN.md`), its
    value at the start state replaces the rollouts: about 420 forward passes, so it can rerun on every change
    in Setup. Rollouts stay as the fallback when weights are missing.
11. **The override.** Setup shows each member's worth in an editable field, and a Compute button fills them in.
    It isn't saved to `box.json`, because it depends on the party and on how far the run has got.
12. **(replaced 2026-11-20, your call: the 7 classes stay and a who head says which die, see Step 7)** **The
    network's outcome changes.** Loss / win with 0-5 deaths says how many died, not who, so it can't
    price a death by worth. The cost is a plain sum over the dead Pokemon, so the expected value needs only:
    the chance of a win, the chance of a win with at least one death (the fixed 0.10), and for each of my
    Pokemon the chance of a win with that one dead. Proposed head (Step 7): 3 classes (loss, clean win, win
    with deaths) plus one "wins and this one is dead" output per Pokemon. Predicting every combination of who
    died (64 classes) isn't needed. The only inexact spot is the 0.05 floor. Until Step 7 lands, the network
    path prices every death at 100.
13. **Stage B's data carries worth.** Computing worth costs far more than playing the battle, so data
    generation draws each scenario's worths at random from the spread Step 5 measures. The search that plays
    the battle uses them, and each shard row records which slots ended dead.

### Steps

#### Step 1: `Pok.WORTH` and the weighted death cost (done 2026-11-16)

`Pok.WORTH` sits after `BASE_IV_SPEED`; `to_battle_array` writes `DEFAULT_WORTH` (100, `idx_const.py`) into each
of my Pokemon, the foe's stay 0. `evaluate_terminal` uses `dead_worth` and `MIN_WIN_VALUE` (0.05), written as
`0.67 - 0.1 · Σw / 100` so worth 100 is bit-identical to the old values (tested); golden moved only in hashes.
Since 2026-11-19 (decision 5) it is `0.90 - 0.33 · Σw / 100`. Step 2's override writes the slot after the array is built. Every old shard and weights file is refused.

#### Step 2: manual worth in Setup and the API (done 2026-11-16)

`PokemonConfig.worth` (0 to `WORTH_CAP` 400, None = 100); `build_battle` writes it for my team only, so
`NeuralNetwork/scenarios.py` can pass worths the same way in Step 6. Setup's card has a Worth box under or beside
Level (empty = 100), kept in the party state only. `/continue_from_node` rebuilds from the session's root array,
so worth carries over. Step 4's Compute fills `worth` on the party members.

#### Step 3: fight list and party projection (done 2026-11-16)

`SearchEngine/worth.py`: `fight_list` (78 fights from Roark for a Chimchar / Male run; a fight met in variants,
like the Elite Four's and Cynthia's 1-1 to 1-4, shares its weight between them; since 2026-11-19 the trainer's own
fight keeps only the trainer, the variant met, at the whole weight) and `project`. A branching line is
one with more than one evolution its gender could take, so a female Kirlia still becomes Gardevoir. Exp moves to
the new level's start. RP's Onix evolves with a Metal Coat, so it waits for the split that reaches one.

#### Step 4: estimator, endpoint, Compute button (done 2026-11-16, reworked the same day)

**(your call, 2026-11-16) Sampled 3v3 searches, not rollouts.** Rollouts from a boss's start state are mostly lost
by a party at the level cap, so bosses read 0 for everyone. A full 6v6 search reads well (Roark: Roserade +0.57,
Infernape +0.25) but needs about 30k iterations per battle, about 35 minutes for the run. So each fight is
`SAMPLES` (60) sub-battles of three of mine against three of the foe's, each searched for `ITERATIONS` (3000)
iterations. A member's effect is the mean value of the sub-battles it's in less the mean of those it sits out of.
A 3v3 is a mid-battle position, so leads, switch-ins and baits can count, which a 1v1 can't. No trainer items in a
sub-battle.

- Fight list: the trainer, then its split's bosses and 3 strongest regulars after it, then later splits' bosses
  (48 fights from Roark for Chimchar / Male). Fights behind the trainer are out.
- Sub-battles are cached by content (`UserData/worth_cache.json`, next to the box, gitignored). A cold run takes
  820 s on the 7800X3D for 6 members; a rerun 0 s; after one level-up 6 s (only the current split is redone,
  later splits are projected to the level cap). Party order doesn't change the samples.
- Setup computes by itself 1.5 s after the party, trainer, starter or player changes, and again after a search.
  A new request replaces a running job, a search stops it (and waits for its thread), and the cache keeps what
  was played. A worth typed by hand (`worth_manual`) stays until cleared. `D_REF` = 0.05 is still the
  placeholder.
- Test-box party from Roark: Staraptor 107 (Dawn 3, Gardenia, Aaron), Infernape 65, Luxray 63 (Lucian, Flint,
  Cyrus 2), Gyarados 51 (Bertha, Wake), Roserade 43 (Roark, Bertha), Onix 35. The Gyarados bait (drawing an
  Electric move for a free switch) didn't show against Volkner with this party; it may with a real Ground type.

**Moves and items by split (2026-11-16; the choice is replaced 2026-11-17 by Step 4b).** A later split's party
fights with the best set it can have by then, not the newest level-up moves (that rule dropped Earthquake from
Garchomp and Mamoswine for Volkner: Garchomp's worth went from 37 to 209 just by keeping it). What stays:
- Move pool (`move_pool`): current moves, level-up moves (all up to the level from Wake's split on, the Move
  Relearner in Pastoria; before that only the new ones), TMs picked up by the split (RP's are unlimited), tutors
  from Wake's split (they open after Maylene).
- Item pool (`item_pool`): the party's own held items and every one reachable by the split, by the sampler's
  ITEM_RANK and UNLIMITED rules, one copy otherwise.
- Pair effects: from the same sub-battles, mean(both) - mean(only one) - mean(only the other) + mean(neither).
  The tooltip shows the two best partners. The bait shows up here: Gyarados + Steelix (immune to Electric) was
  the strongest pair, +0.20 to +0.23, in both parties without a Garchomp. With Garchomp, worth 308 with
  Earthquake against Volkner, Gyarados's best partner became Staraptor.

#### Step 4b: sets by split (code done 2026-11-17, table built 2026-11-18, redone 2026-11-19)

`SearchEngine/packages.py` (mining with lift ≥ 3 on ≥ 3 distinct sets and ≥ 2 species, a (move, move) pair needs a
status move, triangles merge; the hand list; `SUPPORT`), `SearchEngine/sets.py` (judge, search, party level),
`SearchEngine/set_table.py` (builder, `python -m SearchEngine.set_table`, resumable, into `DataBase/SetTable.json`).
`worth()` takes each later split's party from `sets.project_sets`; Step 4's `choose_moves` is the start set,
`choose_items` is no longer called by `worth()`. Plans carry `source` ("table" or "search").
- Judge: my side by MCTS (500 iterations per decision), the foe by its AI. Gauntlets (Roark, Gardenia, Fantina's
  splits, with the boss's trainer items) or, from Maylene's split on (your call, 2026-11-17), chains: each boss's
  team in order two at a time, the second the AI's replacement, no trainer items, the fight's weight shared by size.
  A chain sees a Choice lock, carried HP and boosts against a second foe, at about a duel's cost. Score = mean share of foe HP taken + my HP share left if standing (0 to 2). 3 seeds per target
  that depend only on the target, so every set meets the same luck. Judgments are cached by content (`set:` keys
  in `worth_cache.json`).
- Search: a round screens every candidate (one move in, the item, a package) on the 6 heaviest targets once, judges
  the best 6 on all, and takes the best when it beats the set by 0.01; 8 rounds at most (4 until 2026-11-18, your
  call). Singles: the estimate's best two damaging moves per type (12), frequent TrainerDB status moves (≥ 8 sets),
  boosts, recovery, hazards, the ability's own (Technician, Skill Link, Serene Grace, Simple, Guts). A set with a
  free slot also tries every move of the pool in it (`packages.fill_moves`, your call 2026-11-18). (your call,
  2026-11-19) A set has as many moves as it can, up to 4 (`sets._full`): no moves is impossible and a free slot
  has no point, so a start set with one fills it first, taking each round's best even with no gain, and a shorter
  set (a move worth's fallback) is never a row's best, one of its sets or the app's pick. The Fake Out + Last
  Resort package is the one short set. When a set judged after the search (a move worth's replacement, an item
  alternative) beats its best by 0.01, the search goes on from it (`set_table.build_row`).
- (your call, 2026-11-17) Never proposed: what leaves a battle to luck, since a run is one battle and not the
  average (`packages.LUCK_MOVES`, `LUCK_ITEMS`, `lucky`): evasion (Double Team, Minimize, Bright Powder, Lax
  Incense), the foe's accuracy (Sand Attack, Smokescreen, Flash, Kinesis), one-hit KOs, and (your call,
  2026-11-18) items that work by chance: Quick Claw, Focus Band. Confusion, Attract and low-accuracy sleep stay
  (checked again 2026-11-18). A Choice set has no status move (`sets._sensible`), so the Trick + Choice packages are
  gone; Trick + Iron Ball stays. `Budget.prescreen` (20 by default since the budget tests below): a first look
  on the 2 heaviest targets, only its best 20 go on to the screen.
- (your call, 2026-11-17) The builder runs rows most expensive first (`set_table._cost`: move pool x foe
  Pokemon of the targets x HP x (Def + SpD), log-correlated 0.67 with the sample's times), so few workers sit idle
  at the end. The trial log now keeps every round (its start set's prescreen, screen and full scores, every swap
  with its own) and the prescreen scores.
- Move and item worth (settled): the share of the score lost when the part is swapped for its best judged
  replacement (else the best screened one, judged; else left out).
- Party level: one-copy items go step by step to the member that loses the most without its best set still
  possible. (your call, 2026-11-17) Then the item check: each member's set against its best judged set with another
  item, in the main fight's 12 sub-battles with it (where switching exists, so a Choice lock costs what it costs);
  the other set stays at +0.02 mean value (`item_check` records it). Support sets are tried on the split's main fight, 12 sub-battles with the member (the estimator's own,
  so the kept one costs nothing more), replacing its least worth moves, kept at +0.02 mean value.
- Table: per species, ability and split (3135 rows), judged against every boss of the split, all rival variants, at
  the cap with Hardy and IVs 15; pool = every level-up move to the cap, the split's TMs and tutors, every reachable
  item, without species-only ones (Adamant Orb, Thick Club...). Up to 4 sets: the best with worths, the best set
  of each of the 2 best other items (for the item check), the rest by score. The app keeps a row's sets the member's pool allows, judges them and its
  start set with the real member, and before Wake's split tries its current moves in the best one. No row, or none
  left: the full search. The nature / IV breakpoints weren't done (`KNOWN_GAPS.md`). (your call, 2026-11-18) When
  the member's best isn't the row's first set, its worths are judged with the member (`sets.part_worths`), so the
  support step and the tooltip have them.
- Measured on the 7800X3D (27 sample rows, 8 workers, partly alongside the test suite): a row takes 45-989 s.
  Means per split: Roark 343, Gardenia 304, Fantina 576, Maylene 80, Wake 377, Byron 395, Candice 164, Volkner
  114, Champion 361 s (Wake's and the Champion's include one slow row each, run alongside `pytest -m jit`). The
  whole table: about 256 CPU-hours, 32 hours on 8 workers. A member's full search in the app costs the same, so
  a cold Compute with no table takes hours. Budget, table build and Gate W1 rerun: your call.
- (your call, 2026-11-17) Trial log: each row appends a line to `benchmarks/results/set_trials.jsonl`, every swap
  of its last round (what made it, screen score, full score when judged) and every full judgment, to measure later
  what a package adds across species (by ability, physical / special, split) and prune the lists for the rest.
- Sample build, 2026-11-17 (`--sample 40`, 358 of 360 rows, kept in `benchmarks/results/set_sample_v1/`): 54.5
  CPU-hours, a mean of 548 s a row, so the whole table would take about 60 hours on 8 workers. Roark and Gardenia
  about 115 s, Byron, Fantina and the Champion about 1000 s, one Blissey 9163 s. The slow rows are bulky Pokemon
  with stall sets: twice the decisions per battle (9.3 against 4.3) and big pools (about 250 candidates a round
  against 67). The 100-decision cap is not the cause: replaying every best set once, 2 battles of about 7980 hit
  it. Double Team was the most common move of the best sets (55 rows), Bright Powder the second item (42), and
  26 of the 50 Choice sets carried a status move; the luck list and the Choice rule above came from this.
  Screen and full scores agree at a correlation of 0.81. The trial log only has the last round, around a set
  that's already the best, so it can't say what a package adds across species.
- Budget test, 2026-11-17 (44 sample rows, 5 per split spread by row time, the luck list and Choice rule on,
  iterations kept at 500, partly alongside another run): the new rules alone cut those rows' time by 24%, the
  mean best score 0.768 to 0.744 (evasion's mean gain gone). Against the full budget: the 30-candidate
  prescreen on 2 targets took 0.71x the time, mean score +0.005, 4 rows worse by over 0.03 (worst -0.24), 9
  better; screening on 3 targets 0.77x, -0.003, 8 worse; keeping 4 0.94x, -0.021, 9 worse. Only 26-28 of 44
  rows found the same best set under any of them: the search's path is as noisy as the budget. Full table
  estimate: about 45 hours on 8 workers at the full budget, about 32 with the prescreen.
- Second budget test, 2026-11-18 (the same 44 rows, against the same full-budget results), with the rule set
  beforehand: the cheapest within -0.005 mean score and at most 5 rows worse by over 0.03. A 20-candidate
  prescreen: 0.48x the time, mean +0.008, 4 worse (worst -0.32), 11 better. The 30 prescreen with a 3-target
  screen: 0.58x, -0.004, 9 worse; the 20 with a 3-target screen: 0.53x, -0.011, 10 worse. So the default
  prescreen is 20, about 22 hours on 8 workers for the whole table. Full build started 2026-11-18.
- Full build, 2026-11-18: 3135 rows in 19.3 hours on 8 workers (154 CPU-hours, a mean of 177 s a row), kept in
  `benchmarks/results/set_build_v1/`. Every set passed the rules (pool, engine, luck list, Choice, reachable
  items), and every catchable species, gender and ability projected to every split (8568) has a row. Median
  best score per split: Roark 1.16, Gardenia 0.45, Fantina 0.32, Maylene 0.87, Wake 0.62, Byron 0.94, Candice
  0.80, Volkner 0.61, Champion 0.57. Two search faults: the 4-round cap stopped 260 rows still climbing (their
  last round gained a median 0.055), and in 123 rows a set judged after the search beat the best by over 0.01.
  The app's table path took 2-60 s per member and later split (5 sets judged), the full search 246 s.
- (your call, 2026-11-18) Redo: `python -m SearchEngine.set_table --redo` rebuilds every row with the rules
  above, its judge cache filled from its trial log line, so only what changed is played (the judge is
  deterministic: re-judged sets gave the logged scores).
- Redo, 2026-11-18/19 (8 rounds, the free slot, the continuation, Quick Claw and Focus Band out): about 4 hours
  on 8 workers (29 CPU-hours, 0.19x the first build); 1734 rows played something new (150k judgments). Seeds
  (`build_row(seeds=)`): a redo judges the row's last-build sets again after the search, the ones the rules
  still allow (from the cache, so free), and goes on from one that beats the best by 0.01. They came after the
  first 342 rows, where Lanturn (Champion) and Lucario (Fantina) had lost their first-build best: a Quick Claw
  candidate had held a prescreen slot, so the search took another path to a lower peak. Those 342 got a second
  pass with both builds' lines (0.7 CPU-hours: Lanturn and Lucario back, Sudowoodo at Maylene 0.52 to 0.59).
  Against the first build: 264 rows up (mean +0.10, median +0.07; 91 had used all 4 old rounds), 2808 the
  same, 63 down (mean -0.07), 62 of them from a Quick Claw (92 rows) or Focus Band (17) best; the other, Eevee
  at Wake, by 0.004, under min_gain. No row is below a first-build set the rules still allow by over 0.01.
  Median best per split moved -0.005 (Maylene) to +0.019 (Champion). Ditto has Transform in 8 of its 9 rows
  (Wake: `KNOWN_GAPS.md`). The redo stopped once at row 342 on a PermissionError replacing `SetTable.json`
  (another process reading it); `set_table._replace` now tries again for a few seconds. Log:
  `benchmarks/results/set_redo.log`.
- Sample sets (before chains): Garchomp at Volkner Earthquake / Outrage / Aerial Ace / Stealth Rock @ Choice Band; Byron's
  Gyarados Aqua Tail / Earthquake / Iron Head / Thrash @ Choice Band; Fantina's Luxray Thunderbolt / Crunch /
  Facade / Double Team @ Chesto Berry. Fillers and weak items come out of noise (`KNOWN_GAPS.md`).

#### Step 5: Gate W1 (done 2026-11-19)

`benchmarks/worth_gate.py` (`python -m benchmarks.run worthgate --long`): calibration, the sacrifice, risk and
clean-line positions (`benchmarks/worth_positions.py`) and the arena. Passed 2026-11-19 (your call), D_REF 0.0290.
Step 6 draws from its spread: the 141 members with worth's whole details are in
`NeuralNetwork/data/worth_members.json`, readable in `docs/WORTH_TABLE.md` (`python -m benchmarks.worth_table`,
run again 2026-11-23: the same 125 non-Champion values), the quantiles in the run below.

**Run 2026-11-16** (`python -m benchmarks.run worthgate --long`, 76 minutes, `benchmarks/results/2026-11-16_2148.md`).
D_REF set to 0.0228 (your call).
- Calibration: 36 cost-sample teams, 141 members. Measured D_REF = 0.0228 (placeholder 0.05). At it: 3 at the
  cap, 27 under 10, quantiles 10/25/50/75/90% = 4 / 18 / 59 / 164 / 235. Splits average 86-133, except the
  Champion's at 5 (max 20): its sub-battles barely move with any one member.
- Arena: 40 contested Roark scenarios x 4 seeds, 0.5 s per decision. Win 0.963 (worth 100) vs 0.931
  (computed), paired -0.031 ± 0.037: not significantly lower, but leaning that way. Deaths per win 0.72 vs
  0.87, worth lost per win 88 vs 77; paired worth lost when both won -6.7 ± 21.1, not significant.
- Sacrifice and risk positions weren't built in this run.
- The Champion split's 5: its bench teams can't win. Full battles at 0.5 s per decision won 0 of 12 for the 4
  Champion teams (and 0 of 9 for 3 of the 4 Volkner ones), rollouts 0%. Cynthia's 3v3 sub-battles all came out
  as losses (values 0 to 0.037). When everything is lost no member changes the result, so every effect is near
  0. Not a worth bug: the bench set's late teams are too weak for RP. Leaving the Champion teams out would give
  D_REF = 0.0255 (worths about 11% lower).

**Run 2026-11-19** (`python -m benchmarks.run worthgate --long`, 216 minutes, `benchmarks/results/2026-11-19_1455.md`),
with Step 4b's full-set table and decision 5's new cost. D_REF set to 0.0290, the Champion teams included (your
call). Gate W1 passed (your call).
- Calibration: the same 36 teams and 141 members. Measured D_REF = 0.0290 (`worth.py` has 0.0228). At it: 2 at
  the cap (Wake, Candice), 26 under 10 (15 of them Champion), quantiles 10/25/50/75/90% = 3 / 20 / 70 / 146 /
  243. Splits average 85-159, the Champion's 2 (max 10), for the same reason as on 2026-11-16. Without the
  Champion teams D_REF = 0.0327. Two things changed since 0.0228, the new cost (two deaths at worth 100: 0.24,
  was 0.47) and the sets; the run doesn't tell them apart.
- Positions (`benchmarks/worth_positions.py`), 50 seeds per position and arm, 0.5 s per decision, ace 243 and
  fodder 20: right in 50 of 50 everywhere. Sacrifice: at worth 100 it stays in and loses the ace every time,
  with the worths it loses the fodder every time (the ace attacks once first, then switches out). Risk: worth
  100 keeps the ace in front (dies 10%, the rolls give 12.5%), the worths switch the fodder in (dies 30%, rolls
  31.25%). Clean: Protect in both arms, no HP lost.
- Arena: 40 contested Roark scenarios x 4 seeds, 0.5 s per decision, at D_REF 0.0290. Win 0.925 (worth 100) vs
  0.944 (computed), paired +0.019 ± 0.041: not lower. Deaths per win 0.63 vs 0.70, worth lost per win 82 vs 43;
  paired worth lost when both won -40.1 ± 21.1, significant: more deaths, but of cheaper Pokemon.
- By the gate's criteria every part passes: the fodder given up in the sacrifice, the fodder line and the clean
  line taken, a win rate not significantly lower.
- The worth 100 arm won 0.925, below 2026-11-16's 0.963 (outside today's CI, 0.873-0.957). Not looked into; the
  new cost is one candidate, since a win with two deaths at worth 100 is now worth much less.

#### Step 6: data generation (done 2026-11-19)

Sampler version 3 (`NeuralNetwork/scenarios.py`): each member's worth comes from `NeuralNetwork/data/worth_spread.json`,
drawn after the team (Gate W1's members without the Champion split's 16, your call: 125 values, 13 / 36 / 93 / 158 /
251 at 10-90%). (your call) 60% of teams are set teams (`SET_SHARE`, the scenario's `"sets"`): a member takes the
first `DataBase/SetTable.json` set of its species and ability that is legal at its level with a free item, its
split's row first, then earlier splits'; 32-37% of them get one in Roark (your call: fine), 62-94% later. The bench
and contested sets were redrawn (your call). Shards are format 2: `dead_mask` and `dead_counts` (`datagen.py`'s
docstring), `capped` in the stats; the bookkeeping costs nothing measurable (0 ± 0.6% per iteration). Arena battles
carry `worth_lost`, `summarize` `worth_lost_per_win` (baseline and Gate 2 tables); Gate W1's worth 100 arm strips the
drawn worths. A 3-minute compiled `make_data search` (Roark, 8 workers): 2331 battles, 58% won, none cut off, 431k
states/h (Stage A 412k), 0.28 KB/state, 36% of draws dropped as nearly decided (Stage A 31%). Stage B's data can start.
- Step 7: bit and column i are battle_array Pokemon i (switching never moves a block). `dead_counts` counts wins
  only and sums to Σ d · counts[1 + d]. 11 of the 125 worths are 258 or more, where one death puts a win at the 0.05
  floor, so decision 12's inexact spot binds more often than at worth 100.

#### Step 7: the network (with Stage B's training)

**(your call, 2026-11-20) The 7 classes stay and a who head is added; the 3-class design was dropped.** On
843 shards of Stage B's data, 5.6% of wins end on the 0.05 floor (mostly 3-5 deaths), and there a plain sum
over per-Pokemon outputs is 0.70 below the real value (0.039 over all wins). It can go below a loss (four
deaths at 100: 0.90 - 1.32), and flooring the total doesn't help, since the floor applies per outcome.

**Code done (2026-11-20), training and the gates next.**

- **Who head:** each live Pokemon of mine gets a logit from its own encoding, head2's output and whether it's
  active (`who1` 32 wide, then `who2`; the same weights for every Pokemon, so bench order means nothing).
  Given that k of the live ones die in a win, the chance it's exactly the set S is `prod exp(l_i) / e_k`.
- **Value** (`inference.outcome_value`): every set of the live ones (at most 64) with its count's class,
  priced like `evaluate_terminal`: the 0.10 step, `0.33 · w_i / 100` per death (the ones already dead
  included), the turn penalty and the floor. Exact for any worths and numbers given the outputs, so changing
  them needs no retraining. Every worth at 100 gives the old class formula exactly. `dead` for `_backprop` is
  the classes' expected count (decision 6). An already-dead Pokemon is always in the set, an empty slot never.
- **Labels:** the classes as before; the who head trains on won battles only, -log of the real dead set's
  chance given its size (`train.who_nll`, from `dead_mask`). `soft_target` and lam are unchanged (lam 1.0 by
  default, so the search's counts don't enter), and `dead_counts` stays unused for now. Loss: CE plus
  `WHO_WEIGHT` (1.0) times who_nll, and the best epoch is the lowest sum on validation.
- **Worth is an input:** Pokemon feature `worth` = w / 400 (`WORTH_CAP`), 0 for the foe. `weights.FORMAT` 2,
  so older weights files are refused.
- **Gate 1:** value error against each battle's real worth-weighted value (`trainset.real_values`), the 16
  rollouts scored with their own mean real value (cache `rollouts16w/`), plus a death Brier per live
  Pokemon of mine, reported but not gated. `trainset.CLASS_VALUES` is gone (worth 100 only).
- Tests: torch against `inference.reference`, the compiled forward against it, `outcome_value` against a
  brute-force enumeration and a certain outcome against `evaluate_terminal`, `who_nll` against brute force.
- **Trained, Gate 1 passed (2026-11-20):** `who_all` on 10.0M states of Stage B's data passes Gate 1 in all 9
  splits, every decile within 4.0 points. Brier 0.062 against 0.123 for 16 rollouts, value error 0.033
  against 0.090, death Brier 0.054 against 0.076. The leaf costs 22-31 µs (`docs/NN_MEASUREMENTS.md`).
- **Gate 2 (2026-11-20):** passes overall (+0.060 ± 0.017 at 0.1 s, +0.040 ± 0.017 at 0.5 s), 5 of 9 splits at
  0.1 s and 3 of 9 at 0.5 s. The death cost is 0.07 lower and the worth lost per win drops in every split;
  wins are level at 0.1 s and 3.2 points lower at 0.5 s (`docs/NN_MEASUREMENTS.md`). Waiting for your call.
- **Gate 2 at 10 s per decision (2026-11-21):** passes overall (+0.067 ± 0.029), 4 of 9 splits alone, 8 of
  9 above 0. Wins 2.3 points higher (not significant), death cost 0.043 lower, worth lost per win 55 to 32
  (`docs/NN_MEASUREMENTS.md`). Waiting for your call.
- Then Gate 2 per split and the estimator switch from decision 10.

### Open (your call)

- K regular trainers per split (3), R (1000) and the cap (400).
- Whether far splits should count less after all. With no discount the late game has the most bosses, so it
  carries most of the worth.
- What a branching line (Eevee, Ralts) should be projected as.
- Whether a dead member's slot should be refilled from the box in the "without i" battles. Version 1 leaves it
  empty.
- Whether worth lost, or each slot's share of deaths, should show in Analyze.

### Noticed, not changed

- `propagate_stable_values` (`SearchEngine/my_mcts.py`) has its own `0.1 * avg_dead`. Only the CLI `mcts()`
  print path uses it, so it stays as it is.

### Pending edits to other files

Not made yet (see "How to use this file"). Each is done in the step named.

- (done 2026-11-20) `NN_PLAN.md`: the 7-class value head decision now has Step 7's who head (Step 7).
- `CLAUDE.md`: a line for this file under "Notes files" (not decided, ask first).

## Worth with the network (2026-11-25)

Why: a fresh worth took 11 to 41 minutes a team on the 7800X3D (`docs/WORTH_TABLE.md`), about 45 for the README's
Roark party, and more on a slower PC. Your call (2026-11-25): it has to take seconds, also on a weaker work PC;
the battles get the compute. A missing network gives everyone worth 100 (your call), not the slow way.

**Where the time went.** The README's Roark party (Prinplup, Marshtomp, Luxio, Riolu, Cubone, Bulbasaur), Roark's
fight plus Byron's split (5 of its 48 fights), empty cache: 414 s. Sub-battles 257 s (about 1 s each, 3000
rollout iterations), set judge battles 112 s (1,782 of them, 63 ms each), the item and support checks 43 s. The
progress counter counts a member's set as one step, so it stalls for minutes during the set work.

**Measured** with `python -m benchmarks.worth_net` (`benchmarks/results/2026-11-25_*_worth_net_*.md`), nothing in
the app changed: the network and the table-only sets are patched in, in the worker processes. "net" is
`loop_gen3_policy`'s value of a sub-battle's start, "net N" a search of N iterations with it (UCB with network
leaves, as the data's searches), "rollout 3000" today's.

Member effects against played battles (`effects`), the test that counts, since a member's effect is what worth
sums. 20 fights, one per team of three or more, its split drawn first (Champion 7, Byron 4, Candice 3, Maylene,
Wake and Volkner 2 each, none from Roark to Fantina), 90 members. Each of a fight's 60 sub-battles was played 8
times by a 1000-iteration network search per decision, and each member's effect taken from those values (the two
halves of the seeds correlate 0.94):

| Sub-battle value | Pearson | Spearman | mean abs error | same best member | ms per sub-battle |
| --- | --- | --- | --- | --- | --- |
| rollout 3000 (today) | 0.656 | 0.695 | 0.087 | 14 of 20 | 207 |
| net | 0.642 | 0.614 | 0.090 | 11 of 20 | 0.014 |
| net 50 | 0.725 | 0.662 | 0.082 | 15 of 20 | 2.8 |
| net 100 | 0.728 | 0.671 | 0.082 | 15 of 20 | 4.7 |
| net 200 | 0.733 | 0.685 | 0.080 | 15 of 20 | 9 |
| net 1000 | 0.773 | 0.722 | 0.073 | 14 of 20 | 50 |

- net 50 and net 100 were scored afterwards on the same saved played values (the estimates only, a scratch
  script). The times per sub-battle are the `referee` run's mean.
- With 90 members, a difference under about 0.1 in correlation is noise. The referee plays with the network, so
  it may lean toward the network's view.

Single sub-battles (`referee`): 108, three per team, 63 of them from the Champion split, each played 16 times.
Played mean 0.36; rollout 3000 reads 0.12 on average, the network 0.25. Pearson / Spearman with played: rollout
3000 0.73 / 0.90, net 0.68 / 0.70, net 200 0.77 / 0.82, net 1000 0.83 / 0.88. Rollouts rank single sub-battles
best but read far too low; on member effects (above) that advantage is gone.

Against today's worths (`agree`): Gate W1's 36 teams, 141 members, today's worths from
`NeuralNetwork/data/worth_members.json`. Each arm's D_REF is its own members' mean raw effect. "old-sets" plays
the sets today's run chose, "table" takes each later split's set straight from `DataBase/SetTable.json` (the
row's best set the member can learn and the run has the item for, no judge battles):

| Arm | D_REF | Spearman with today | same best member | median abs diff | seconds per team (mean / max) |
| --- | --- | --- | --- | --- | --- |
| net-old-sets | 0.0361 | 0.637 | 20 of 36 | 36 | 0.7 / 1.3 |
| net-table | 0.0370 | 0.683 | 21 of 36 | 33 | 1.0 / 2.5 |
| net50-table | 0.0352 | 0.751 | 21 of 36 | 29 | 5.7 / 12.6 |
| net200-table | 0.0344 | 0.779 | 21 of 36 | 25 | 21.3 / 48.3 |
| net-table-600 | 0.0336 | 0.650 | 21 of 36 | 38 | 4.4 / 9.2 |

- The table's sets don't move the worths (net-old-sets against net-table), though they match today's sets in
  only 232 of 543 (member, split), items in 297. 56 found no row entry that fits (an item the run lacks, a move
  the member can't have yet) and kept their projected moves, where today runs a full set search.
- 600 sub-battles per fight instead of 60 didn't get closer to today's: the gap is the value, not the sampling.
- The spread keeps its shape: net50-table 10 / 33 / 90 / 146 / 248 at 10 to 90%, today's 13 / 36 / 93 / 158 /
  251.
- The biggest moves: the Champion split's teams no longer read near 0 (Salamence 13 to 243 in net-table), since
  the network tells apart fights that rollouts lose every time; a few early aces drop (Chimchar at Roark 355 to
  154, Grotle at Gardenia 251 to 75).
- Times are with 8 workers at once, so a little slower than alone, and they vary: net50-table's first run took
  6.5 / 16.4 s. Its file was deleted by mistake and the run repeated (`2026-11-25_2231`), with the same worths.

**Landed the same day** (your call: no gate, the 50-iteration search). `worth(..., net=)` searches every
sub-battle with the network for `NET_ITERATIONS` (50), takes a later split's sets from the table as they are
(`sets.table_set`), and scales by `D_REF_NET` 0.0352; without `net` it's the old way, which the benchmarks keep
using. The backend passes the app's network; when it doesn't load, the job ends with a message and every member
stays 100. A sub-battle's cache key carries the network's file name, so `CACHE_VERSION` stays 1 and the old
rollout entries stay valid for the old way. The progress counter wasn't changed: with table sets the only
uncounted work is the item and support checks, under a second a split.

In the app (JIT, the README's Roark party, empty cache): 12.7 s for a fresh worth, 1.3 s from the cache. The
worths moved from 83 / 182 / 81 / 203 / 12 / 142 to 146 / 77 / 68 / 203 / 11 / 177 (Prinplup, Marshtomp, Luxio,
Riolu, Cubone, Bulbasaur). The tooltip shows the table's sets with their starred moves.
