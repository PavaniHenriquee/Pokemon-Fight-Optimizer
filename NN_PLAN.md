# Neural Network: Implementation Plan

Plan approved 2026-11-05. Revised 2026-11-14: the engine now runs the whole game, so the scope is every singles trainer up to the Champion, and this file was split in three.

## How to use this file across sessions

- Start a session with: "Read `NN_PLAN.md` and `CLAUDE.md`, then do Step N." This file is the whole plan. The other two are only for looking things up:
  - `docs/NN_MEASUREMENTS.md`: the machine, the test fights and every benchmark table. Read it when a step needs a number.
  - `docs/NN_LOG.md`: what the finished steps did and measured (Step 1, Step 1a), the original reasoning behind each decision, and the sheet's errors. Read it when you need to know why.
- Steps run in order. Each starts with a short note of what will change and waits for your OK (CLAUDE.md), and ends with its checks run.
- When a step lands, tick its box and replace its text here with two or three lines: what landed and what a later step must know. Its notes, deviations and numbers go in `docs/NN_LOG.md`, its tables in `docs/NN_MEASUREMENTS.md`. Anything noticed but not fixed goes in `KNOWN_GAPS.md`.
- A _gate_ is a measured check that decides whether the next step is worth doing. Write the result and wait for your call. Stopping at a gate is a fine outcome: rollouts keep working, and nothing depends on the network until Step 9.
- No step changes `Engine/`, so golden snapshots must not move. If they do, something is wrong.
- Measure, train and use the network on the home PC (Ryzen 7 7800X3D). The i5-8400 machine is only for editing source, so timings from it don't go in these files.
- Before running any benchmark, check which processor this is. On the 7800X3D, run it. On the i5-8400, don't: write "needs benchmark" with what to run in that step's text here, and run it the next time work happens on the home PC.

| Step | Topic                                             | Status |
| ---- | ------------------------------------------------- | ------ |
| 0    | This file and pointers                            | [x]    |
| 1    | Renegade Platinum learnsets in PkDB               | [x]    |
| 1a   | Values for `best_action`                          | [x]    |
| 1b   | Move `_select_expand`'s hot parts into njit       | [ ]    |
| 2    | Scenario sampler, arena, whole-game baseline      | [ ]    |
| 3    | State encoder (replaces the shell), coverage test | [ ]    |
| 4    | njit inference and weights file                   | [ ]    |
| 5    | Data generation                                   | [ ]    |
| 6    | Training, offline check (Gate 1)                  | [ ]    |
| 7    | Search integration, full-battle check (Gate 2)    | [ ]    |
| 8    | Improvement loop (Gate 3)                         | [ ]    |
| 9    | Ship: backend, UI, installer, docs                | [ ]    |
| 10   | Policy head and PUCT (Gate 4)                     | [ ]    |

## Goal and scope

Better decisions in the same search time, especially in fights that don't converge today. The target is a 5x speed multiple: search with the network plays as well as today's search does with five times the time. It's measured in full battles at equal wall clock per decision, never in iterations per second, and reported per split.

In scope: every singles trainer in `TrainerDB.json`, Roark split to Champion split.

Out of scope: double and multi battles and the post-game (`KNOWN_GAPS.md`, Out of scope), threaded or batched inference (MCTS stays single-threaded), and opponent modelling (the trainer AI is known).

**Two stages (your call, 2026-11-14).** One network for the whole game, brought up in two stages:

- **Stage A, the Roark split.** Its fights are cheap, so the whole pipeline (Steps 5 to 7) runs there first, with Gates 1 and 2 on Roark-split scenarios.
- **Stage B, all 9 splits.** The same steps again with data from every split and the gates reported per split.

Steps 2 to 4 are built for the whole game from the start. Only the data, the training and the gates are staged.

## Where things stand (2026-11-14)

- **Engine:** 467 moves, 123 abilities, 165 items. `NOT_IMPLEMENTED` is empty and every TrainerDB team runs. All 456 level-up moves in PkDB's learnsets are in MoveDB.
- **Trainers:** 464 over 9 splits. 450 of their 1,381 Pokemon hold an item and 74 trainers have bag items.

  | Split    | Trainers | Top level | Teams of 6 |
  | -------- | -------- | --------- | ---------- |
  | Roark    | 34       | 16        | 1          |
  | Gardenia | 45       | 26        | 1          |
  | Fantina  | 54       | 33        | 1          |
  | Maylene  | 62       | 39        | 3          |
  | Wake     | 35       | 44        | 4          |
  | Byron    | 77       | 52        | 12         |
  | Candice  | 22       | 56        | 1          |
  | Volkner  | 57       | 62        | 8          |
  | Champion | 78       | 78        | 31         |

- **State:** 4788 `int32` (12 Pokemon of 395, then 48 field slots). A Pokemon is 88 base slots, 3 ability slots, 4 moves of 73 and 12 item slots. Levels and exp change mid-battle (`Engine/experience.py`), and there are three phases, Baton Pass included.
- **Search:** `c` 0.3, `ROOT_C` 1.2, no risk term (Step 1a). The app has no iteration budget: it runs until 30,000 visits on a finished path, Stop or the memory reserve (`docs/ENGINE_NOTES.md`, Search details).
- **Speed:** the four early test fights run 19-34% fewer iterations/s than in the 2026-11-05 tables, and a rollout there now costs 31-95 µs (2.5 µs in Dallas). Nothing past Roark has been measured.
- **Shell:** `NeuralNetwork/models.py` still imports and compiles, and `benchmarks/` uses it. It reads a small part of today's state.
- **Data the plan used to fetch from the sheet is in the repo:** `EncounterDB.json` (83 locations in story order, evolution lines and methods), `ItemLocationDB.json` (218 item and 100 TM pickups by location), and `UserData/box.json` filled from a save import.
- **Not in the repo:** a table saying which locations come before which split, and which species can learn which TM. Step 2 needs both.

## Design decisions

The current list. The reasoning and numbers behind the 2026-11-05/06 ones are in `docs/NN_LOG.md`.

- **(your call) `heuristic_prob` stays 0.48.** Rollouts keep real randomness. Every comparison is against today's rollouts. Don't propose raising it or adding hand-written preferences to strengthen the search.
- **(your call) The sheet's Complete version (COM lines) is the source of truth for game data.**
- **(your call) No fixed time target.** The seconds per decision in Step 2 and Gate 2 are measurement points, not goals.
- **(your call) Training uses the RTX 5070 Ti, dev only.** PyTorch comes from `requirements-train.txt`. It isn't in `RUNTIME` in `build_python.py`, and the backend never imports it.
- **(your call, 2026-11-14) One network for the whole game, staged** (Goal and scope).
- **(your call, 2026-11-14) The 2026-11-05/06 tables are kept as the early-game baseline.** Step 2 measures the whole-game one. Don't re-run the long benchmark on the four old fights to refresh them.
- **The value head outputs 7 classes:** loss, or win with 0-5 more deaths. `value`, `win` and `dead` are computed at run time from the classes with `evaluate_terminal`'s formula, so changing its numbers needs no retraining. Classes that can't happen given who is alive are masked. `_backprop` takes that value, with `wins` and `dead` as fractions. Look at this again at Step 6: a value per Pokemon (`KNOWN_GAPS.md`) would change what the classes have to say.
- **Inference is hand-written njit, no torch or ONNX at run time.** Weights are one flat `float32` array passed as an argument, never a module global (Numba freezes globals and its cache doesn't see them). Kernels need `@njit(fastmath=True)` and must slice before the inner loop (`row = w[a:b]`, then `row[j]`): an index with an unknown offset is 17x slower.
- **Shared encoders (DeepSets style).** Move features go through a move encoder and are pooled per Pokemon. Pokemon features plus that pool go through a Pokemon encoder. My active, foe active, both bench means and the field go through 2 hidden layers to the 7 classes. Bench order means nothing. The 64k candidate (move 56→32, Pokemon 104→64, 296→128→128→7) was sized on the early game: Step 3 derives the input widths again and Step 6 picks the width.
- **The encoder gets engine-computed matchups:** damage as % of HP both ways, with the helpers `rollout_pref` uses and a fixed roll, so encoding draws no RNG.
- **Move, ability and item ids become embeddings through a name vocabulary stored in the weights file,** remapped at load, so alphabetical id shifts don't break a model.
- **A coverage table stops the rot.** Every `Pok`, `Move`, `Flags`, `Sec`, `Item` and `Field` name and every `VolStatus`, `VolStatus2` and `SideCondition` bit is listed as encoded or deliberately ignored, and a test fails on an unlisted name.
- **Benchmarks live in `benchmarks/`, outside `NeuralNetwork/`.** Step 7 adds `NeuralNetwork` to `BACKEND_DIRS`, which would ship them in the installer and put their reports in the Numba cache hash.
- **Labels come from search-played battles.** Rollout labels are only for bringing up the pipeline, because rollouts don't value avoiding deaths.
- **Data is stored raw:** `battle_array` plus the raw outcome class, in compressed shards under `.nn_data/` (gitignored), stamped with a layout hash and refused on mismatch. Encoding happens on the fly, so encoder changes don't invalidate data.
- **Data generation runs as independent single-threaded processes** with no shared tree: 8 workers, each pinned to its own physical core (logical CPUs 0, 2, ..., 14), or 7 with the trainer on core 0. The parent compiles to the Numba cache first.
- **Rollouts stay.** They're the default until a gate says otherwise, and the fallback when weights are missing or don't match.

## Steps

### Steps 0, 1 and 1a: done

- **Step 1:** every species in `PkDB.json` has its Renegade Platinum level-up `learnset`, and six species' stats were corrected to their COM lines. The importer is gone (commit ecd4903), so learnsets are edited by hand now.
- **Step 1a: values for `best_action`.** Decided 2026-11-06: `c` 0.3, `ROOT_C` 1.2, and CVaR removed from the code. The full tables and reasoning are in `docs/NN_LOG.md`. One result later steps need: at about 200 iterations per decision `ROOT_C` 1.2 loses to 0.3 (Roark weak 2.1% against 8.7%), and by 1000 the difference is gone.

### Step 1b: move `_select_expand`'s hot parts into njit

Approved 2026-11-05, not started. It comes before Step 2 so the baseline and every later wall-clock number are measured on the faster search. It also raises the data rate in Step 5. No training involved, and it's worth doing whatever the gates say.

- Profile inside `_select_expand` first. It's 38-83% of an iteration in the four test fights and isn't broken down yet. Candidates: `GameState` creation in `clone`, `NodeSnapshot.from_state`'s Python bench loops, `Node` creation, and the Python overhead around `best_slot`, `valid_action_mask`, `node_key` and `step_arr` at each tree level.
- Write a short note with the profile and the proposed change, and wait for your OK, because this is an architecture decision. There are two sizes: keep `Node` objects and move per-node work into njit, or keep the tree in flat arrays with selection as one njit call. The second is the bigger gain, but it also touches `backend/serializer.py`, `SearchEngine/helper.py` and everything else that reads nodes (Continue, Auto-continue, `reconstruct_battle_array`).
- MCTS stays single-threaded. `c` and `ROOT_C` don't change.

Done when: `pytest` and `pytest -m jit` pass, and iterations/s before and after on the test fights are in `docs/NN_MEASUREMENTS.md` (`python -m benchmarks.run search`).

### Step 2: scenario sampler, arena, whole-game baseline

No network yet. This defines how everything later gets judged, and it measures the baseline that replaces the early-game tables.

- `NeuralNetwork/scenarios.py`, seeded, for one split or all of them:
  - Foe: a TrainerDB entry with its held items, bag items and terrain. A rival variant is only drawn with a matching starter (`if_starter`, `if_player`).
  - My team: size 1-6, level from the trainer's top level -3 to +2.
  - Species pool: what `EncounterDB.json` offers up to that trainer's split, evolved by its `evolutions`. "Lv. N" can be applied directly; stones and the other methods need a rule. **The table of which locations come before which split doesn't exist yet.** It goes in a small data file for your review. Some slots (10-20%) come from all of PkDB for robustness.
  - Moves: the latest 4 learned at or below the level, with some older picks and some of PkDB's `tutor` moves mixed in. **TM moves can't be drawn today:** `ItemLocationDB.json` says where each TM is, but nothing says which species learn it. Your call in this step: add that data, or leave TM moves to real teams.
  - Ability from PkDB, random nature, IVs and gender, a known exp so level-ups happen mid-battle, and sometimes a held item that `ItemLocationDB.json` offers by that split.
  - Fights that 32 of today's rollouts call nearly decided are mostly dropped, since they teach little. Rollouts read low, so check the thresholds against search results first.
- `_build_battle` lives in `backend/main.py`, and importing `backend` turns on the backend cache and deletes old cache folders. So extract its body into `Utils/helper.py` and have the backend call it. `benchmarks/fights.py` has its own copy today.
- `NeuralNetwork/arena.py`: full battles for an agent, where an agent is a search budget, a leaf evaluator and optional `c` / `ROOT_C`. Single-action decisions skip the search. It reports win %, deaths per win, mean value, CVaR15 of value, confidence intervals and decisions/s, overall and per split. Arms play the same scenarios so differences are paired. Budgets are wall clock per decision, with at most 8 pinned workers and nothing else heavy running.
- `NeuralNetwork/data/bench_set.json`: fixed scenarios stored by name, so id shifts don't change them. About 300 from the Roark split for Stage A. For Stage B, every split, weighted toward bosses (Gym Leaders, rivals, Galactic commanders, the Elite Four, the Champion), with its size set from the measured cost per battle. Real teams from the box can be added as a read-only copy; nothing here writes `UserData/`.
- Baseline, today's rollouts at 0.02 s, 0.1 s, 0.5 s and 2 s per decision:
  - First the Roark-split set.
  - Then a small sample from each split to learn what a late fight costs: decisions per battle, µs per iteration, how often the stop rule fires. A 6-against-6 fight at level 50+ has never been timed, so size Stage B from this.
  - Results go in `docs/NN_MEASUREMENTS.md`.
- Add a few later fights to `benchmarks/fights.py` (which ones is your call), so `quick` stops timing the early game only.

Tests: every sampled scenario builds in every split, the same seed gives the same scenario, and an arena smoke run works at tiny budgets.

### Step 3: state encoder

Rewrites the contents of `NeuralNetwork/models.py` against today's layout. Only `benchmarks/` imports it. Keeps its `_write_*(out, offset, ...)` pattern and widths derived from name tuples (CLAUDE.md rule). `split_features` and the import-time dummy compile go away, and that check moves to a test.

- Per move: static part (type, category, power, accuracy, priority, crit, multi-hit, effects, flags that change outcomes) and dynamic part (PP, `move_blocked`, matchup damage, KO flag, effectiveness).
- Per Pokemon: HP, stats, level, stages, status, both volatile bitmaps, timers and locks, types, ability and item ids, the item block (consumed, knocked off, Embargo), what the AI knows.
- Field: weather and turns, effective weather, Gravity, Trick Room, both sides' conditions with their timers and layers, terrain, phase including Baton Pass, pending opp move, AI items, the AI's last-turn facts.
- Order: actives first, then bench by party slot, zeros for empty or fainted. Keep the slot map for the policy head later.

Tests in `tests/test_nn_features.py`: coverage table complete, widths match, array not mutated, no RNG consumed. Add a line to the move checklist in `docs/ENGINE_NOTES.md`. Budget: 10 µs or less per encode under JIT. That was set on a smaller state, so if it can't be met, write the measured number and what it costs against a rollout.

Done when: `pytest` and `pytest -m jit` pass, with `test_jit_smoke.py`'s `SOURCE_DIRS` extended.

### Step 4: inference and weights file

- `NeuralNetwork/inference.py`: `@njit(fastmath=True)` forward over the flat weights, offsets derived in one place, static move embeddings computed once per search and passed in. Returns the 7 class probabilities with impossible classes masked.
- `NeuralNetwork/weights.py`: `.npz` load and save with no torch dependency, holding weights, name vocabularies, encoder version, layout hash, engine source hash and training config. A layout or encoder mismatch refuses to load. An engine hash mismatch only warns. A model is 250 KB at 64k parameters and 3.4 MB at 870k, so weights are committed under `NeuralNetwork/weights/`.

Tests in `tests/test_nn_inference.py`: output matches a stored fixture, probabilities sum to 1, shuffling bench slots doesn't change the output, a mismatched file is refused. Budget: 30 µs or less per leaf including encoding on the home PC, measured with random weights.

### Step 5: data generation

`NeuralNetwork/datagen.py`. The parent compiles to the Numba cache, holds the PC awake while it runs (`SetThreadExecutionState`, since the PC sleeps after 45 idle minutes), then spawns 8 workers, each pinned to its own physical core with `psutil` and seeded through njit (`_seed_numba`). Each worker plays sampled scenarios and writes shards.

- Pipeline bring-up: states from rollout play, labelled by 16 of today's rollouts each. These labels only prove the pipeline works.
- Real data: battles played by search at a fixed budget per decision (1000 or 5000 iterations, chosen when this step starts). Each decision records the state, the root's outcome-class distribution for the chosen action, root visit shares (stored now, used by Step 10), the valid-action mask, and later the battle's real outcome class.
- **Stage A:** Roark-split scenarios. The old estimate was 2.5-3.5M states per 8-hour night at 1000 iterations from the early hard fights; measure it again.
- **Stage B:** all 9 splits, the same number of battles from each to start. The rate comes from Step 2's cost sample. Later fights have more decisions and cost more per iteration, so expect fewer battles per night.

Add `.nn_data/` to `.gitignore`. Tests: a shard round-trips, and a wrong layout hash is refused.

### Step 6: training and Gate 1

`NeuralNetwork/train.py`, with torch from `requirements-train.txt`. One process encoding on the fly is enough to start. Cross-entropy on the 7 classes against a soft target that mixes the real outcome and the search's root distribution. Train/validation split is by scenario, never by state. Export through `weights.py`. A parity test checks torch against the njit forward (`pytest.importorskip("torch")`).

The width is chosen here, on validation error against forward time: the 64k candidate first, then the measured wider sizes (134k to 870k, 17-69 µs) if it runs out of capacity. Stage B is where that's most likely.

**Gate 1**, on held-out scenarios, Stage A on the Roark split and Stage B on every split:

- Lower Brier score on win and lower value error than a 16-rollout estimate from today's rollouts.
- Predicted win % within 5 points in each decile.

Failing means more or better data or features. It does not move on to Step 7. In Stage B, a split that fails while the others pass gets more data from that split first.

### Step 7: search integration and Gate 2

- `_evaluate_leaf(state, net)` next to `_rollout` in `SearchEngine/my_mcts.py`: exact `evaluate_terminal` on terminal states, the network otherwise.
- `_backprop` takes the value from the classes. The rollout path behaves exactly as before.
- Used by `mcts_loop` and `_mcts_worker`, switched by a `net` argument. Default off.
- Add `NeuralNetwork` to `BACKEND_DIRS` in `Utils/jit_cache.py`, which also adds it to the installer. `source_hash` ignores `.npz`, which is correct because weights are run-time arguments.
- `c`, `ROOT_C`, `prune_dominated` and the stop rule's `CONVERGED_VISITS` were set for noisy rollouts. Try other values as arena arms, and change defaults only with your OK. Include a smaller `ROOT_C` at 0.02 s (Step 1a's result above).

Tests in `tests/test_search.py`: per-action rows add up with fractional wins and deaths, terminal leaves are exact, nodes stay valid (structural, as usual).

**Gate 2**, on the bench set at 0.02 s, 0.1 s and 0.5 s per decision, Stage A on the Roark split and Stage B on every split:

- Mean battle value above today's rollouts, with the 95% CI of the paired difference above 0.
- CVaR15 no worse.
- In Stage B, no split clearly worse than rollouts (its paired CI entirely below 0).
- Record how much more time rollouts need to match it. That is the speed multiple, and the target is 5x.

If it fails, try in this order: mix the network with today's rollouts at the leaf, short rollouts ending in a network evaluation, more data from Step 8's loop. If none work, stop here and keep whichever arm the arena favours.

### Step 8: improvement loop and Gate 3

`NeuralNetwork/loop.py`, unattended overnight, holding the PC awake like Step 5: generate with the current best search, train, run the arena against the previous best, keep the new model only if it wins. The arena runs alone because its budgets are wall clock. It runs on all splits. **Gate 3**: stop when two generations in a row fail to improve.

### Step 9: ship

- `BattleConfig` option, on by default only if you say so after Gate 2. Clear fallback to rollouts when weights are missing or mismatched. `_warm_up` compiles the network path.
- Backend and `frontend/src/types.ts` report which evaluator ran, with a small indicator in the top bar. Win probability stays the primary metric.
- Installer builds with the weights, without torch or `.nn_data/`.
- Update CLAUDE.md (Layout, Commands, how to retrain), the notes files and the README paragraph.

### Step 10: policy head, PUCT and Gate 4

- Per-action logits over `ACTION_ORDER`'s 11 slots: moves from their move embedding, switches from that Pokemon's embedding, masked by `valid_action_mask`. Trained on the visit shares stored since Step 5.
- A new `best_slot_puct` next to `best_slot`. `Node` gets a `priors` slot filled by the same forward as the leaf value, and expansion tries high-prior actions first instead of random ones.

**Gate 4**: beats the best value-only arm at equal wall clock. Otherwise it stays off.

## Side tracks (not scheduled, your call)

- **Flat values in hard fights.** When all leaf values are near 0, exploration dominates (12% of visits after 230k iterations in Roark weak). Normalizing values to the range seen in the tree is the usual fix and can be tested as an arena arm.

## Risks

- **One network from level 5 to 78.** The plan's sizes and data estimates came from four fights at level 12-18. The whole game has 505 species, 467 moves, weather, hazards, set-up and held items, so it may need a wider network and far more data than Stage A suggests. Stage B's gates per split are there to show it.
- **What a late fight costs is unknown.** No fight past Roark has been timed. Data generation, the arena and the baseline itself could be several times slower there, which Step 2's cost sample measures before anything is sized.
- **Sampler versus your real teams.** TM moves can't be drawn and the availability table is a judgement call. Report the bench set by trainer, and add real teams from the box.
- **Engine changes make a model stale.** The engine is complete, so this now means bug fixes rather than new moves. Retraining must stay one command. Layout mismatches refuse to load and engine changes warn.
- **It may simply not win.** In the early fights rollouts plus search already win 93-99% of both Roark fights at about 2 s per decision. The gates exist so that gets found out early.
