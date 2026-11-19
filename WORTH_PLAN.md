# Pokemon Worth: Implementation Plan

Plan written 2026-11-16, revised the same day (worth in the battle state, real magnitudes). Goal: give each of
my Pokemon a **worth**, so the search knows how much each death costs: which one to sacrifice when one is
forced, and whether a risk of losing this one is worth taking.

## How to use this file across sessions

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
| 5    | Calibration, risk positions and arena (Gate W1)        | [ ]    |
| 6    | Data generation: worth drawn, `dead_mask` in shards    | [ ]    |
| 7    | Network: worth as input, per-slot death outputs        | [ ]    |

**(your call, 2026-11-16) Steps 1 to 6 land before `NN_PLAN.md`'s Stage B data is generated.** Worth changes
how the search plays (two deaths can beat one), so data made without it teaches the network the old values.
Stage A's Roark data stays the proof of concept it already is.

## The problem

`evaluate_terminal` (`SearchEngine/mcts_eval.py`) only counts deaths: a clean win is 1.0, a win with one death
0.57, each further death -0.10, a loss 0. Losing the team's ace scores the same as losing its weakest member
(`KNOWN_GAPS.md`, Search; `docs/NN_LOG.md`, Step 1a's notes). So the search can't pick the right sacrifice, and
it can't tell a risk to the ace from a risk to fodder.

## Design decisions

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
5. **(your call) The step for the first death stays fixed.** Any death is a big loss, so even fodder is worth
   keeping alive. The cost is

   `cost(D) = 0.33 · [D not empty] + Σ_{i in D} 0.10 · w_i / 100`

   and `win value = max(0.05, 1 - cost(D) - turn penalty)`.
   - The 0.33 is the fixed step: every win with a death is at least that far below a clean win.
   - Worth 100 for everyone gives exactly today's `0.67 - 0.1 · dead`, so the default changes nothing: the same
     seeded tree and comparable benchmarks.
   - The 0.05 floor keeps any win above a loss, whatever the worths.
   - The loss, the turn penalty and the unfinished-battle heuristic don't change.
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
12. **The network's outcome changes.** Loss / win with 0-5 deaths says how many died, not who, so it can't
    price a death by worth. The cost is a plain sum over the dead Pokemon, so the expected value needs only:
    the chance of a win, the chance of a win with at least one death (the fixed 0.33), and for each of my
    Pokemon the chance of a win with that one dead. Proposed head (Step 7): 3 classes (loss, clean win, win
    with deaths) plus one "wins and this one is dead" output per Pokemon. Predicting every combination of who
    died (64 classes) isn't needed. The only inexact spot is the 0.05 floor. Until Step 7 lands, the network
    path prices every death at 100.
13. **Stage B's data carries worth.** Computing worth costs far more than playing the battle, so data
    generation draws each scenario's worths at random from the spread Step 5 measures. The search that plays
    the battle uses them, and each shard row records which slots ended dead.

## Steps

### Step 1: `Pok.WORTH` and the weighted death cost (done 2026-11-16)

`Pok.WORTH` sits after `BASE_IV_SPEED`; `to_battle_array` writes `DEFAULT_WORTH` (100, `idx_const.py`) into each
of my Pokemon, the foe's stay 0. `evaluate_terminal` uses `dead_worth` and `MIN_WIN_VALUE` (0.05), written as
`0.67 - 0.1 · Σw / 100` so worth 100 is bit-identical to the old values (tested); golden moved only in hashes.
Step 2's override writes the slot after the array is built. Every old shard and weights file is refused.

### Step 2: manual worth in Setup and the API (done 2026-11-16)

`PokemonConfig.worth` (0 to `WORTH_CAP` 400, None = 100); `build_battle` writes it for my team only, so
`NeuralNetwork/scenarios.py` can pass worths the same way in Step 6. Setup's card has a Worth box under or beside
Level (empty = 100), kept in the party state only. `/continue_from_node` rebuilds from the session's root array,
so worth carries over. Step 4's Compute fills `worth` on the party members.

### Step 3: fight list and party projection (done 2026-11-16)

`SearchEngine/worth.py`: `fight_list` (78 fights from Roark for a Chimchar / Male run; a fight met in variants,
like the Elite Four's and Cynthia's 1-1 to 1-4, shares its weight between them) and `project`. A branching line is
one with more than one evolution its gender could take, so a female Kirlia still becomes Gardevoir. Exp moves to
the new level's start. RP's Onix evolves with a Metal Coat, so it waits for the split that reaches one.

### Step 4: estimator, endpoint, Compute button (done 2026-11-16, reworked the same day)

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

### Step 4b: sets by split (code done 2026-11-17, table built 2026-11-18)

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
  free slot also tries every move of the pool in it (`packages.fill_moves`, your call 2026-11-18). When a set judged
  after the search (a move worth's replacement, an item alternative) beats its best by 0.01, the search goes on
  from it (`set_table.build_row`).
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
- Sample sets (before chains): Garchomp at Volkner Earthquake / Outrage / Aerial Ace / Stealth Rock @ Choice Band; Byron's
  Gyarados Aqua Tail / Earthquake / Iron Head / Thrash @ Choice Band; Fantina's Luxray Thunderbolt / Crunch /
  Facade / Double Team @ Chesto Berry. Fillers and weak items come out of noise (`KNOWN_GAPS.md`).

### Step 5: Gate W1

- **Calibration.** Compute `d_i` for the bench set's teams (`NN_PLAN.md` Step 2) and set `D_REF` to their mean,
  so an average Pokemon is worth 100. Report the spread: how often the 400 cap is hit, how many land near 0.
- **Sacrifice positions.** A sacrifice is forced and the right one is known (an ace plus fodder). With computed
  worth the search should give up the fodder in most played-out battles.
- **Risk positions.** Two lines with the same win chance: one risks the ace a little, the other risks fodder
  more. The search should take the fodder line. And one where a clean line exists: it must still take it, for
  fodder too.
- **Arena.** Win rate, deaths per win and worth lost per win, computed worth against worth 100. The win rate
  must not be significantly lower.

Results go to `benchmarks/results/`. Wait for your call.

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

### Step 6: data generation (before Stage B's data)

- `NeuralNetwork/scenarios.py` draws a worth per team member from Step 5's measured spread (a sampler version
  bump, so the bench set is redrawn or keeps worth 100: your call at this step).
- `NeuralNetwork/datagen.py` writes `dead_mask` (6 bits: which of my slots ended dead) next to `outcome`.
- The arena and the gates report worth lost per win next to deaths per win.
- Tests: a shard round-trips `dead_mask`; a scenario's worths are the same for the same seed.

After this step, Stage B's data run can start.

### Step 7: the network (with Stage B's training)

This replaces `NN_PLAN.md`'s 7-class value head. Confirm the design below with me when the step starts, then
rewrite that decision in `NN_PLAN.md`.

- **Outcome classes go from 7 to 3:** loss, clean win, win with deaths. The split into 1-5 deaths is no
  longer used by the value.
- **One output per Pokemon of mine:** "wins and this one is dead", a sigmoid computed from that Pokemon's own
  encoding plus the shared context, like Step 10's policy head scores switches. Bench order means nothing to
  the network, so it can't be an output per slot position.
- **Known cases are fixed, not predicted:** a Pokemon already dead gets the win chance itself, an empty slot
  gets 0. This replaces `inference.mask_classes`' masking of impossible death counts.
- **Value:** `P(win) - 0.33 · P(win with deaths) - Σ 0.10 · w_i / 100 · P(win and i dead)`, computed at run
  time from the outputs, so changing the numbers still needs no retraining. `dead` for `_backprop` and the
  app's average deaths is the sum of the per-Pokemon outputs.
- **Labels:** both come from Step 6's `dead_mask` and `outcome`. `trainset.CLASS_VALUES`, `soft_target`,
  `weights.CLASS_NAMES` and Gate 1's value error follow the new outputs. How the search's root distribution
  (`counts`, 7 classes today) feeds the soft target has to be settled here: datagen may need to store per-slot
  death counts of the iterations too, so decide it before Step 6's shard format is frozen.
- Worth becomes an encoded input (`coverage.py`, `ENCODER_VERSION`), so the network can learn that the search
  plays differently around a valuable Pokemon.
- A parity test against `inference.reference`. Gates 1 and 2 run with the scenarios' worths.
- Then the estimator switch from decision 10.

## Open (your call)

- K regular trainers per split (3), R (1000) and the cap (400).
- Whether far splits should count less after all. With no discount the late game has the most bosses, so it
  carries most of the worth.
- What a branching line (Eevee, Ralts) should be projected as.
- Whether a dead member's slot should be refilled from the box in the "without i" battles. Version 1 leaves it
  empty.
- Whether worth lost, or each slot's share of deaths, should show in Analyze.

## Noticed, not changed

- `propagate_stable_values` (`SearchEngine/my_mcts.py`) has its own `0.1 * avg_dead`. Only the CLI `mcts()`
  print path uses it, so it stays as it is.

## Pending edits to other files

Not made yet (see "How to use this file"). Each is done in the step named.

- `NN_PLAN.md`: the 7-class value head decision is replaced by Step 7's head (Step 7).
- `CLAUDE.md`: a line for this file under "Notes files" (not decided, ask first).
