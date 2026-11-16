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
| 1    | `Pok.WORTH` slot and the weighted death cost           | [ ]    |
| 2    | Manual worth in Setup and the API                      | [ ]    |
| 3    | Fight list and party projection                        | [ ]    |
| 4    | Worth estimator, `/worth` endpoint, Compute button     | [ ]    |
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

7. **Computed worth is how much the rest of the run suffers without that Pokemon.** For each fight F and member
   i, `drop_i(F) = V(party, F) - V(party without i, F)`. V is the mean `evaluate_terminal` value, at worth 100
   for everyone, of R rollouts from the start of the battle. Then `d_i = Σ_F weight_F · max(0, drop_i(F)) /
   Σ_F weight_F`, and `w_i = round(100 · d_i / D_REF)`, capped at 400.
   - `D_REF` is one fixed number, the drop that counts as an average Pokemon. Step 5 measures it on the bench
     set. It is a constant, not the party's mean, so a team of six fodder gets six low worths.
   - The measure uses value rather than win rate, so a strong team that wins everything still shows which
     member prevents deaths.
8. **Fight list: the rest of the run.** Every boss (`scenarios.is_boss`) from the selected trainer's split up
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
10. **Rollouts estimate it,** at R = 1000 per fight and variant. Estimated cost (not measured): about 60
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

### Step 1: `Pok.WORTH` and the weighted death cost

- Add `WORTH` to `Pok` in `Models/idx_const.py`, then `python generate_constants.py`. `Utils/build.make_pokemon`
  writes 100 on my side unless given a worth, 0 on the foe's.
- `evaluate_terminal` reads `_POK_WORTH` of each of my dead Pokemon and applies decision 5. No signature changes.
- Check what else walks the block: `node_key` (worth is constant in a battle, so it shouldn't be in the key),
  Transform, Baton Pass and anything that copies a whole block must leave the slot with its party slot.
- `NeuralNetwork/coverage.py` has to list the new slot. Until Step 7 it is "deliberately ignored".
- Golden snapshots: only the new slot may differ. Re-bless and explain (`docs/TESTING_NOTES.md`).
- Tests in `tests/test_search.py`:
  - worth 100 everywhere gives today's numbers exactly;
  - one ace death (worth 300) scores below two fodder deaths (worth 20 each);
  - any death scores at least 0.33 below a clean win;
  - a win never scores at or below a loss, at the 400 cap with five deaths and the full turn penalty;
  - a seeded search builds the same tree with worth 100 as before the change.
- `KNOWN_GAPS.md`: replace the "every Pokemon is worth the same" line. Note in `NN_PLAN.md` that old shards
  are refused from here on, and that Stage B's data waits for Step 6 of this file.

### Step 2: manual worth in Setup and the API

`PokemonConfig.worth: int | None` (`backend/main.py`), None meaning 100. `frontend/src/types.ts` and
`ConfigureView.tsx` get a worth field per party member. `/continue_from_node` needs nothing new if it rebuilds
from the stored battle array: check that it does.

### Step 3: fight list and party projection

A new `SearchEngine/worth.py`, plain Python outside the hot path:
- `fight_list(trainer, starter, player)` returns (trainer, weight) pairs, as in decision 8;
- `project(party, split)` raises the party to a later split, as in decision 9.

It reuses `scenarios.trainers_of`, `is_boss`, `top_level`, `SPLIT_TOP`, `LEADER_WEIGHT`, `evolution_works` and
`knows_by`, and builds battles with `Utils/build.build_battle`.

Tests: the list's order and weights, a projection never lowers a level, the rival variant matches the run, a
Gible projected to the Champion split is a Garchomp with moves a Garchomp learns by then, a stone evolution
waits for the split that reaches the stone, and a branching line stays as it is.

### Step 4: estimator, endpoint, Compute button

- `worth(party, trainer, starter, player, seed) -> (w, details)` runs rollouts on battles built at worth 100.
  `details` holds each fight's drop per member, for a tooltip in Setup.
- `POST /worth` runs in a background thread with progress over the WebSocket, and is refused while a search
  runs. MCTS stays single-threaded, and nothing here runs in parallel.
- Setup's Compute button fills the fields. Manual edits win until the next Compute.
- Until Step 5 sets `D_REF`, it is a placeholder marked as such.
- Tests: deterministic under a seed; a weak Pokemon that never evolves (Unown, say: check its Renegade
  Platinum stats and learnset first) scores below a strong attacker; an early Magikarp or Gible scores above
  that weak one, since Gyarados and Garchomp are what the later fights see; nothing writes to `UserData/`.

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

- `NN_PLAN.md`: every shard made before Step 1 is refused after it; Stage B's data waits for Step 6 of this
  file (Step 1). The 7-class value head decision is replaced by Step 7's head (Step 7).
- `KNOWN_GAPS.md`: replace the "every Pokemon is worth the same" line (Step 1).
- `docs/ENGINE_NOTES.md`: the search section's "risk comes from the price of a death" gets the worth rule
  (Step 1).
- `CLAUDE.md`: a line for this file under "Notes files" (not decided, ask first).
