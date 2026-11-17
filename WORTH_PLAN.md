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
| 4b   | Sets by split: TrainerDB packages, judged by search    | [ ]    |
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

### Step 4b: sets by split (decided 2026-11-17)

Replaces Step 4's move choice (`choose_moves`: the coverage score, one status slot, `UNSCORED_MOVES`) and item
choice (`choose_items`: 1v1 duels on the damage estimate). The estimate only sees one hit's damage, and picking
moves one at a time, then items, can't build a set whose parts are worth nothing alone. So it never finds
Recover + Toxic, Wish + Protect, Rest + Sleep Talk, Fake Out + Last Resort only, Toxic Orb + Facade + Guts,
Power Herb + SolarBeam.

- **(your call) One set per member per split:** up to four moves and a held item chosen together, from Step 4's
  pools. Fewer than four moves is allowed (Last Resort). The ability stays as it is, but it decides which
  packages make sense (Guts, Poison Heal, Natural Cure, Early Bird, Technician, Skill Link, Serene Grace, Simple,
  Swift Swim).
- **(your call) Candidates come from TrainerDB plus a short hand-written list.** Showdown's sets are left out:
  they assume the whole game's moves and items, not what an early or mid split reaches.
  - Mining: across TrainerDB's Pokemon, the (move, move), (move, item) and (move, ability) pairs that appear
    together more often than chance (lift) become packages. The designer's sets are curated Gen IV sets from
    this game.
  - Hand list: only what mining misses. Sleep (Rest + Sleep Talk, Chesto Berry, Natural Cure, Shed Skin, Early
    Bird), stall (Recover, Roost, Wish with Protect, Toxic, Leech Seed), setup (a boost with Substitute or
    recovery), turn-locked (Endure + Salac Berry + Flail or Reversal, Substitute + Focus Punch, Fake Out + Last
    Resort), Toxic and Flame Orb, Power Herb, Trick with a Choice item or Iron Ball.
  - A package is tried only if every part is in the split's pools and the engine runs it (`DataBase/support.py`).
- **Search over sets:** start from a coverage set and try swaps: one move, the item, or a whole package. A swap
  stays when the judge scores it higher. The list only says what to try. Whether it's good is up to the search
  (no hand-written preferences, as with the rollout's randomness).
- **(your call) The judge depends on the split:**
  - Roark's, Gardenia's and Fantina's splits: a gauntlet. One member against the boss's whole team in the AI's
    send order, scored by foes taken down and HP left. Early on one setup Pokemon can sweep a gym, because the
    Gen IV AI rarely switches, and hazards hit every new foe.
  - From Maylene's split on: 1v1 duels against each of the split's boss Pokemon from full HP, since one
    Pokemon no longer sweeps a team there.
  - Support sets (screens, Baton Pass, Healing Wish, a weather setter for a partner, Trick Room, hazards outside
    a gauntlet) only show at team level, so they're judged in the 3v3 sub-battles, after each member has its
    own set.
  - Gauntlets and duels are played by MCTS, not by the damage estimate.
- **Move and item worth** in the tooltip: the judge's score lost when that move or item is swapped for its best
  replacement. Settle at the step.
- **(your call) No time budget at first:** run it, measure the cold and warm times on the home PC, then decide.
  The content cache covers gauntlets and duels too.
- **(your call, 2026-11-17) Stored sets: a precomputed table plus the cache.**
  - A set table, built once on the home PC and kept in `DataBase/`: for each species, ability and split, the
    best few sets from the gauntlet or the duels. The table doesn't depend on the party. From Wake's split on
    the pool doesn't depend on current moves either; before it, a run's current moves can add to the table's
    sets.
  - Each set says what it needs to stay the best: the nature (grouped by its effect on the stat that matters:
    +, neutral, -) and an IV range. Proposal: the ranges come from breakpoints, not samples. The split's boss
    stats are fixed, so the IVs where a speed order or a KO flips can be computed exactly. Between two
    breakpoints the set's results don't change.
  - The app looks up the member's row by its real nature and IVs, judges only that shortlist, and caches the
    result by content. The party-level parts (one-copy items, support sets in the 3v3s) are still worked out
    for each party.
  - The table is large, and that's fine. It's also useful on its own: Setup or the Tracker could show a split's
    best set (which TM to teach).
  - (your call) The engine is considered final, so the table has no engine version.
- Watch for:
  - Short searches lean on rollouts, and random rollouts (0.48) waste a stall set's turns, so stall can score
    low. Duels may need more iterations than the 3v3s (search tuning: your call).
  - The rollout gaps in `KNOWN_GAPS.md` carry over: Sleep Talk while asleep with nothing it can call, Trick Room
    weighed like any status move, Baton Pass and Healing Wish on the last Pokemon.
  - A noisier set choice makes worth jump (Garchomp 37 to 209 with one move): seed it and cache it.
- Gate W1's D_REF (0.0228) was measured with the old choice. Whether Step 5's calibration runs again after this
  step: your call.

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
