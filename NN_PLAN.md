# Neural Network: Implementation Plan

Plan approved 2026-11-05. Revised 2026-11-14: the engine now runs the whole game, so the scope is every singles trainer up to the Champion, and this file was split in three.

## How to use this file across sessions

- Start a session with: "Read `NN_PLAN.md` and `CLAUDE.md`, then do Step N." This file is the whole plan. The other two are only for looking things up:
  - `docs/NN_MEASUREMENTS.md`: the machine, the test fights and every benchmark table. Read it when a step needs a number.
  - `docs/NN_LOG.md`: what the finished steps did and measured (Step 1, Step 1a), the original reasoning behind each decision, and the sheet's errors. Read it when you need to know why.
- **(your call, 2026-11-16) After Step 7 comes `WORTH_PLAN.md`, then Stage B, then Step 8.** `WORTH_PLAN.md`'s Steps 1-6 land before Stage B's data is generated (worth changes how the search plays, and its Step 1 changes the layout, so every existing shard is refused). Stage B is Steps 5 to 7 again on all 9 splits, with `WORTH_PLAN.md`'s Step 7 (the worth-aware value head) as its training. **Since `WORTH_PLAN.md` Step 1 landed (2026-11-16), every shard and every weights file made before it (`.nn_data/models`, `search_roark_1000` included) is refused by `layout_hash`;** Stage B's data waits for that plan's Step 6 (landed 2026-11-19).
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
| 1b   | Move `_select_expand`'s hot parts into njit       | [x]    |
| 2    | Scenario sampler, arena, whole-game baseline      | [x]    |
| 3    | State encoder (replaces the shell), coverage test | [x]    |
| 4    | njit inference and weights file                   | [x]    |
| 5    | Data generation                                   | [x]    |
| 6    | Training, offline check (Gate 1)                  | [ ]    |
| 7    | Search integration, full-battle check (Gate 2)    | [x]    |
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

- **State:** 4800 `int32` (12 Pokemon of 396, then 48 field slots). A Pokemon is 89 base slots (`WORTH` included), 3 ability slots, 4 moves of 73 and 12 item slots. Levels and exp change mid-battle (`Engine/experience.py`), and there are three phases, Baton Pass included.
- **Search:** `c` 0.3, `ROOT_C` 1.2, no risk term (Step 1a). The app has no iteration budget: it runs until 30,000 visits on a finished path, Stop or the memory reserve (`docs/ENGINE_NOTES.md`, Search details).
- **Speed:** the four early test fights run 19-34% fewer iterations/s than in the 2026-11-05 tables, and a rollout there now costs 31-95 µs (2.5 µs in Dallas). Step 2 timed every split: 31-44 µs per iteration and 6-15 searched decisions per battle throughout (`docs/NN_MEASUREMENTS.md`).
- **Encoder:** `NeuralNetwork/models.py` encodes the whole state (Step 3): 6,264 floats and 84 ids, 5.6-9.0 µs per state.
- **Data the plan used to fetch from the sheet is in the repo:** `EncounterDB.json` (83 locations in story order, evolution lines and methods), `ItemLocationDB.json` (218 item and 100 TM pickups by location), and `UserData/box.json` filled from a save import.
- **Added in Step 2:** `NeuralNetwork/data/availability.json` (which locations, methods and items each split reaches) and PkDB's `tms` (RP TM/HM compatibilities from the DEX tab). Since Step 6: PkDB's `wild_items` and `female_share` (DEX tab) and `availability.json`'s `berry_trees`, `npc_berries`, `marts` and `pickup` ([pp]).

## Design decisions

The current list. The reasoning and numbers behind the 2026-11-05/06 ones are in `docs/NN_LOG.md`.

- **(your call) `heuristic_prob` stays 0.48.** Rollouts keep real randomness. Every comparison is against today's rollouts. Don't propose raising it or adding hand-written preferences to strengthen the search.
- **(your call) The sheet's Complete version (COM lines) is the source of truth for game data.**
- **(your call) No fixed time target.** The seconds per decision in Step 2 and Gate 2 are measurement points, not goals.
- **(your call) Training uses the RTX 5070 Ti, dev only.** PyTorch comes from `requirements-train.txt`. It isn't in `RUNTIME` in `build_python.py`, and the backend never imports it.
- **(your call, 2026-11-14) One network for the whole game, staged** (Goal and scope).
- **(your call, 2026-11-14) The 2026-11-05/06 tables are kept as the early-game baseline.** Step 2 measures the whole-game one. Don't re-run the long benchmark on the four old fights to refresh them.
- **The value head outputs 7 classes:** loss, or win with 0-5 more deaths. `value`, `win` and `dead` are computed at run time from the classes with `evaluate_terminal`'s formula, so changing its numbers needs no retraining. Classes that can't happen given who is alive are masked. `_backprop` takes that value, with `wins` and `dead` as fractions. Look at this again at Step 6: a value per Pokemon (`KNOWN_GAPS.md`) would change what the classes have to say. **(your call, 2026-11-20) The 7 classes stay, and `WORTH_PLAN.md` Step 7 adds a who head:** a logit per live Pokemon of mine says which die given how many, and the value goes over every set of the dead (at most 64), priced with each one's worth and the floor like `evaluate_terminal`. Worth is a Pokemon input, and the weights file is format 2.
- **Inference is hand-written njit, no torch or ONNX at run time.** Weights are one flat `float32` array (plus a small `int64` `dims` array) passed as arguments, never module globals (Numba freezes globals and its cache doesn't see them). Kernels need `@njit(fastmath=True)` and must slice before the inner loop (`row = w[a:b]`, then `row[j]`): an index with an unknown offset is 17x slower.
- **Shared encoders (DeepSets style).** Move features go through a move encoder and are pooled per Pokemon. Pokemon features plus that pool go through a Pokemon encoder. My active, foe active, both bench means and the field go through 2 hidden layers to the 7 classes. Bench order means nothing. The 64k candidate (move 56→32, Pokemon 104→64, 296→128→128→7) was sized on the early game: Step 3 derived the input widths again (move 95, Pokemon 131, field 132) and Step 6 picks the width.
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

### Step 1b: done (2026-11-15)

`Node` objects stay. The snapshot's arrays are filled in njit (`_fill_snapshot`), and each tree level is one njit call (`_select_step`, `_expand_step`), which builds exactly the same seeded tree as before. +11% to +29% iterations/s on the test fights. What's left of select/expand (45-72 µs) is mostly the trainer AI pick and `step_arr`, engine work, so a later speed-up has to come from there or from fewer levels, not from the tree code.

### Step 2: done (2026-11-15)

`NeuralNetwork/scenarios.py` draws seeded scenarios for any split (`scenario(seed, split, trainer)`, plain JSON with names), `Utils/build.py` is the one battle builder, `NeuralNetwork/arena.py` plays agents on pinned workers, and `python -m benchmarks.run baseline [--long]` runs the baseline. `NeuralNetwork/data/bench_set.json` is frozen: 300 Roark-split scenarios and a cost sample of 12 per split. (your call, 2026-11-15) Redrawn with sampler version 2 (berries from trees, NPCs and marts, wild held items, Pickup, gender ratios, levels capped at the split's Gym Leader; `scenarios.SAMPLER_VERSION`, checked by `load_bench_set` and `run.json`). (your call, 2026-11-19) Redrawn again with version 3, the contested set too (`WORTH_PLAN.md` Step 6: a worth per member, set teams), so Stage A's recorded numbers are on the old sets. Its baseline (`benchmarks/results/2026-11-15_2317.md`) is in `docs/NN_MEASUREMENTS.md`, after version 1's. `benchmarks/fights.py` has `LATER_FIGHTS` (10 bosses and one other trainer per split) for `search`. Baseline in `docs/NN_MEASUREMENTS.md`, notes in `docs/NN_LOG.md`.

What later steps must know:

- A late fight costs about what an early one does, so Stage B needs no special sizing for cost. Past 0.5 s per decision the Roark set shows no gain.
- **(your call, 2026-11-15) No CVaR** in the arena or the gates: Step 1a showed it didn't help, and on this set it was 0 for every arm.
- **(your call, 2026-11-15) Nearly decided means 32 rollouts win 90% or more** (`arena.nearly_decided`): search won all 93 of those. They're dropped from the bench set (redrawn by `python -m NeuralNetwork.make_bench_set`) and Step 5 drops them too. A 0 stays, search still wins 13-21% there.
- Open: the Stage B bench set's size and boss weighting. Cost doesn't limit it (3,900-8,200 battles an hour at 0.5 s, before the filter).

### Step 3: done (2026-11-15)

`NeuralNetwork/models.py`: `encode(battle_array, feats, ids, slot_map)` fills caller buffers (`new_buffers()`), no allocation, no RNG, array untouched. `feats` is `MOVES [12][4][95]` (68 static + 27 dynamic), `POKS [12][131]`, `FIELD [132]`, 6,264 floats; `ids` holds species, ability, item per slot and the 48 move ids. `NeuralNetwork/coverage.py` lists every slot and bit, `tests/test_nn_features.py` holds it to that. 5.6-9.0 µs per encode under JIT (`docs/NN_MEASUREMENTS.md`).

What later steps must know:

- The static move block is read from `MOVE_TABLE` by id (`write_move_static`), so Step 4 can compute it once per id. Hidden Power's type and every variable power are in the dynamic block.
- Offsets: `MOVES_OFFSET`, `POKS_OFFSET`, `FIELD_OFFSET`, `MOVE_IDS_OFFSET`. Slots are my active, my bench by party slot, foe active, foe bench; `slot_map` gives the battle_array Pokemon (0-11) per slot.
- Matchup damage is an expected value: resist berries on the first hit, multi-hit by expected hits, Triple Kick, Present, Beat Up and Bide included. Counter, Mirror Coat and Metal Burst count 0 (`KNOWN_GAPS.md`).
- At these widths the 32/64/128 candidate is 81k parameters and 22 µs full, 10.3 µs with the move part cached (`docs/NN_MEASUREMENTS.md`). Step 4's 30 µs per leaf needs the cached move part.

### Step 4: done (2026-11-15)

`NeuralNetwork/weights.py` (numpy only: `Model`, `save`, `load`, `random_model`, `check`) and `NeuralNetwork/inference.py` (`pack(model) -> (w, dims)`, `evaluate`, `forward`, `new_buffers`, `reference`). The leaf costs 19-27 µs with encoding, Roark to Champion, at 32/64/128 on random weights (`docs/NN_MEASUREMENTS.md`). Notes in `docs/NN_LOG.md`.

What later steps must know:

- **(your call, 2026-11-15) The id-only part of each first layer is folded at load,** not cached per search: one row per engine move id (static features, embedding, bias) and per species, ability and item id. Embedding widths cost nothing at run time, and there's no vocabulary remap in the kernel.
- The file stores training-form parameters (`move.W`, `pok.W`, `head1.W`, ..., W as (out, in) like `torch.nn.Linear`, the input orders in `weights.py`'s docstring), so Step 6 exports a state_dict by those names into `weights.Model` and calls `save`. Vocabulary row 0 is `<unk>`, row 1 `<none>` (engine id 0).
- **(your call, 2026-11-15) The fixture is `inference.reference`,** the unfolded network in float64 numpy, not stored numbers. Step 6's parity test compares torch against it. `test_jit_smoke.py` compares the compiled fastmath forward against it (1e-4).
- Classes are `weights.CLASS_NAMES`; `layout_hash()` (battle_array only, for Step 5's shards) and `encoder_hash()` with `ENCODER_VERSION` are in `models.py`. Bump `ENCODER_VERSION` when a feature's meaning changes without its name changing.
- Champion is at 27 µs, so a wider network from Step 6's table goes past 30 µs per leaf. The cheapest saving is in `encode` (`KNOWN_GAPS.md`).

### Step 5: done (2026-11-15)

`NeuralNetwork/datagen.py` (play, label, write and read shards) and `NeuralNetwork/make_data.py`, the command line: `python -m NeuralNetwork.make_data search` (Roark split, 1000 iterations, 7 hours, 8 pinned workers, PC held awake), `bringup`, `--split all`, `--minutes`, `--workers 7`. `keep_awake` moved to `Utils/keep_awake.py`. Rates on the 7800X3D: search 412k states/h (2.9M per 7-hour night), bring-up 24M/h, 0.24-0.27 KB per state compressed (`docs/NN_MEASUREMENTS.md`). Notes in `docs/NN_LOG.md`.

What later steps must know:

- **(your call, 2026-11-15) 1000 iterations per decision, 7-hour runs.**
- A shard is `.nn_data/<run>/<first seed>.npz`: `states` (n, 4800) int32, `counts` (n, 7) the outcome classes of the iterations through the chosen action (bring-up: of 16 rollouts), `visits` (n, 11) the root's visits per `ACTION_ORDER` slot (zeros in bring-up), `mask`, `decision`, `outcome` (the battle's real class), `seed` (the scenario, so Step 6 splits by it), `split` (index into `SPLITS`) and `meta`. `datagen.read_shard` refuses another layout and warns on an engine change. Since `WORTH_PLAN.md` Step 6 (format 2): `dead_mask` (my slots fainted at the battle's end) and `dead_counts` (n, 6), per slot the iterations through the chosen action that won with it fainted, and `capped` in the stats.
- Only decisions with more than one valid action are stored. Scenarios come from seeds `DATA_SEED` up, 40% bosses, nearly decided ones and bench-set ones dropped. With `--split all`, seed s plays `SPLITS[s % 9]`.
- The same settings resume the same run folder (`run.json` refuses others). Two runs from these 10-minute measurements are in `.nn_data/`: `measure_bringup` (4.05M states, 951 MB) and `measure_search_1000` (72k states).
- (your call, 2026-11-19) Stage B's run is `.nn_data/search_all_1000/` (sampler version 3), started with `make_data search --split all --hours inf`: no time limit, it runs until its window is closed, and the same command resumes it. Log: `.nn_data/search_all_1000.log`. (your call, 2026-11-20) Stopped at 7.0M states after about 14 h at 497k states/h: 16,854 shards, about 675k battles (38% won, 0 cut off at 300 decisions), 703,140 held-out rows, 167k nearly decided scenarios dropped.

### Step 6: training and Gate 1

`NeuralNetwork/train.py`, with torch from `requirements-train.txt`. One process encoding on the fly is enough to start. Cross-entropy on the 7 classes against a soft target that mixes the real outcome and the search's root distribution. Train/validation split is by scenario, never by state. Export through `weights.py`. A parity test checks torch against the njit forward (`pytest.importorskip("torch")`).

The width is chosen here, on validation error against forward time: the 64k candidate first, then the measured wider sizes (134k to 870k, 17-69 µs) if it runs out of capacity. Stage B is where that's most likely.

**In progress (2026-11-15).** Built: `NeuralNetwork/trainset.py` (split by seed hash, one scenario in 10 held out; njit `encode_rows`; `soft_target`), `train.py` (torch `ValueNet`, `ShardStream`, `export`), `gate.py` (Gate 1 scoring, 16-rollout baseline cached under `.nn_data/<run>/rollouts16/`) and the command line `python -m NeuralNetwork.make_model train|gate` (models in `.nn_data/models/<name>/`). `tests/test_nn_train.py` holds torch to `inference.reference`. (your call, 2026-11-15) Search data only. The overnight run `search_roark_1000` (7 workers) started 2026-11-15. A 3-epoch smoke on the 72k measurement states already beats rollouts on both errors but isn't calibrated at `lam` 0.5. `lam` 1.0 is much closer (the search's counts are rollout outcomes, which are pessimistic), so sweep `lam` on the night's data. That run is sampler version 1 (no berries or wild items on my side), kept as the proof of concept; later data uses version 2.

**Results (2026-11-16), `docs/NN_MEASUREMENTS.md`.** The data run stopped after 6 h: 190k battles, 2.10M states. Every model beats 16 rollouts on both errors by a wide margin (Brier 0.07 against 0.18, value error 0.038 against 0.116). `lam100` (lam 1.0, 32/64/128) passes Gate 1 Stage A, but the same settings with another seed miss calibration by 4 points in one decile. lam 1.0 is best on validation CE, 48/96/192 doesn't beat 32/64/128, and the learning curve still drops about 0.025-0.03 CE per doubling of data. Every run stopped at epoch 2-9 of the 20-epoch schedule. A 6-epoch schedule that anneals fixes it: validation CE 0.529, Brier 0.064, value error 0.033, and both seeds pass Gate 1 with every decile within 4.4 points (`lam100_e6_s0`, `_s1`). 6 epochs and lam 1.0 are now `make_model train`'s defaults. **Gate 1 Stage A: passed**, Step 7 next (your call).

**Stage B results (2026-11-20), `docs/NN_MEASUREMENTS.md`.** The data is `search_all_1000`, 7.0M states. The head is still the 7-class one, without worth. `all_100` (32/64/128, all the data) beats 16 rollouts in every split: Brier 0.064 against 0.124, value error 0.028 against 0.066. It passes Gate 1 overall and in 8 of 9 splits. Byron misses calibration by 0.3 points (5.3 in decile 7), about the size of the noise. The learning curve hasn't flattened: from 25% on, each doubling still gives 0.020 CE, 0.004 Brier and 0.0015 value error, less than Stage A's slope. 48/96/192 overfits at this size (lower train loss, validation CE 0.472 against 0.466). Waiting for your call.

**The who head (2026-11-20), `docs/NN_MEASUREMENTS.md`.** (your call) `WORTH_PLAN.md` Step 7 before more data, and the run went on to 10.0M states. `who_all` (32/64/128, a 32-wide who head, worth as an input) passes Gate 1 Stage B overall and in all 9 splits: Brier 0.062 against 0.123, worth-aware value error 0.033 against 0.090, every decile within 4.0 points (Byron's miss is now 3.5). Validation CE 0.454. The leaf costs 22.1-30.7 µs with the who head and the set enumeration. Gate 2 per split next.

**Gate 2 Stage B (2026-11-20), `docs/NN_MEASUREMENTS.md`.** The contested set has 300 scenarios per split now. `who_all` against rollouts passes overall at both budgets (+0.060 ± 0.017 at 0.1 s, +0.040 ± 0.017 at 0.5 s), but per split only 5 of 9 pass at 0.1 s and 3 of 9 at 0.5 s, none significantly below 0. The gain is all fewer deaths (death cost 0.07 lower in every split). Wins are level at 0.1 s and 3.2 points lower at 0.5 s: the network's search gains less from more time than rollouts do (2.0 points of wins against 4.3). A split's CI (±0.05) is wider than the effect, and at 0.5 s the splits don't differ beyond noise. Waiting for your call.

**Gate 2 at the app's search length (2026-11-21), `docs/NN_MEASUREMENTS.md`.** (your call) 10 s per decision, about 150k iterations, on the first 100 contested scenarios per split. `who_all` passes overall, +0.067 ± 0.029, the same size as at 0.1 s on these scenarios (+0.069), so the gap doesn't shrink with time. 4 of 9 splits pass alone (a split's CI is ±0.09) and 8 of 9 are above 0. Rollouts stop improving after 0.5 s (+0.010 in value for 20x the time) while the network keeps going (+0.041): at 10 s wins are 2.3 points higher (not significant) and the death cost 0.043 lower, deaths per win 0.85 to 0.62, clean wins 34% to 45%. The network at 0.1 s matches rollouts at 10 s in value. Network battles take 15.1 decisions against 10.5 and the stop rule fires less (24% of decisions against 35%). Waiting for your call.

**How much data (added 2026-11-15).** The night's run is 7 hours because of the time available, not a measured need. Its states are correlated (about 11 per battle, all with the battle's outcome), so battles are the real sample size. Draw a learning curve once the run ends: train the chosen width on 5%, 10%, 25%, 50% and 100% of the training battles (a subset by seed, so whole battles; the same held-out scenarios every time), and plot validation cross-entropy, Brier and value error against battles. Where it flattens sets the battles per split for Stage B's runs, with some margin, since later splits have more variety than Roark's. A wider network moves the point, so run the curve again if Step 6 picks a wider one. `make_model train --share 0.25` trains on the first quarter of the shards, and validation always uses all of them.

**Gate 1**, on held-out scenarios, Stage A on the Roark split and Stage B on every split:

- Lower Brier score on win and lower value error than a 16-rollout estimate from today's rollouts.
- Predicted win % within 5 points in each decile.

Failing means more or better data or features. It does not move on to Step 7. In Stage B, a split that fails while the others pass gets more data from that split first.

### Step 7: done (2026-11-16)

`my_mcts._evaluate_leaf(state, net)` (exact `evaluate_terminal` on terminal states, `inference.Net.leaf_value` otherwise: P(win), expected deaths over wins, the class values less the turn penalty times P(win)), `net` in `mcts_loop` and `Session.net`, both None (rollouts) by default. `NeuralNetwork` is in `BACKEND_DIRS`. Arena arms `Agent(..., "network", weights=...)`, `python -m benchmarks.run gate2|gate2c [--long]`. **Gate 2 Stage A: passed (your call, 2026-11-16) on the contested set** (`contested_set.json`, `make_bench_set --contested`): +0.084 ± 0.050 at 0.1 s, +0.082 ± 0.047 at 0.5 s, network 0.1 s level with rollouts 0.5 s. On the whole bench set only 0.02 s passed. Notes in `docs/NN_LOG.md`, tables in `docs/NN_MEASUREMENTS.md`.

What later steps must know:

- **Gate 2 is reported on the contested set** (32-rollout win share above 0 and at most 0.5, `arena.contested`) with the bench set next to it. Hopeless and easy fights dilute the bench set: no evaluator moves them. Stage B needs a contested set per split.
- The gain is mostly fewer deaths (0.34-0.43 per win against 0.61-0.78), and network battles search more decisions (19-20 against 11-12). A Roark network leaf costs what a rollout does (about 40 µs per iteration), so the gain is in what each iteration is worth, not in more of them.
- ROOT_C 0.3 was worse than 1.2 with the network. `c`, `prune_dominated` and `CONVERGED_VISITS` weren't tried as arms.
- The 5x speed multiple isn't pinned down: network 0.1 s against rollouts 0.5 s is +0.033 ± 0.049. A 2.5 s rollout arm on the contested set would settle it.
- If Stage B's Gate 2 fails, the fallbacks in order: mix the network with rollouts at the leaf, short rollouts ending in a network evaluation, more data from Step 8's loop.

### Step 8: improvement loop and Gate 3

`NeuralNetwork/loop.py`, unattended overnight, holding the PC awake like Step 5: generate with the current best search, train, run the arena against the previous best, keep the new model only if it wins. The arena runs alone because its budgets are wall clock. It runs on all splits. **Gate 3**: stop when two generations in a row fail to improve.

**Plan (proposed 2026-11-21, waiting for your OK).** Measurements in `docs/NN_MEASUREMENTS.md`: "Why network battles take more decisions" and "How much data".

- **Why now.** In 11% of contested battles `who_all`'s search stalls: 10+ decisions that don't hurt the foe (Protect, Rest, Substitute, switching back and forth). There its estimate is 88% while those battles win 54%. The search finds positions the network overrates, and the training data, played by the rollout search, rarely has them. More of the same data doesn't fix it: the models on 25%, 50% and 100% of `search_all_1000` play 15.9, 16.0 and 15.7 turns per contested battle. The loop trains on the positions the network's own search reaches, labelled by how they really ended. (your call, 2026-11-21) Step 8 comes before Step 10, and the first generation searches 1000 iterations per decision.
- **8a. Data from the network's search.**
  - `datagen.search_counts` takes a net: leaves go through `_evaluate_leaf(path_state, net)` like `arena.search`, and `play_search` passes it on.
  - `make_data search --model <name>` loads `.nn_data/models/<name>/value.npz`. The run folder carries the model's name and `run.json` its weights hash, so a run can't resume with other weights.
  - Shard format 3 adds `q`: per root action slot, the mean backed-up value (`root.stats[:, 1] / root.stats[:, 0]`, 0 where unvisited), in rollout runs too. With `visits`, it's what Step 10 picks its target from, since format 2 keeps outcome counts for the chosen action only. Readers take formats 2 and 3.
  - A network leaf has no outcome class or dead set, so `counts` and `dead_counts` stay 0 in those runs. lam 1.0 doesn't read them, and `make_model train` refuses a lam below 1 on such shards.
  - Tests: a network run's shard round-trips, `q` matches the root's stats, and a run refuses to resume with other weights.
  - A 10-minute run measures states per hour before the first night. The estimate is about 400k (the network's iterations cost about 18% more than rollouts' at 0.1 s), so about 3M states a night.
- **8b. Training.** From scratch every generation, on every folder so far (`search_all_1000` plus each generation's), with `make_model train`'s defaults: 22 minutes for 9M rows today, about 50 at 20M. Held-out scenarios stay held out, since the split hashes the seed. If the stall estimates don't move, the fallback is weighting the newest generation's rows up.
- **8c. Checks per generation,** all at fixed iteration counts, so the results don't depend on load and the loop can run with the PC in use:
  - Gate 1 on `search_all_1000`'s held-out set, per split, so nothing regresses.
  - Calibration on the newest generation's held-out rows, positions the current best's search played: estimated against real win, by decile and by the run of decisions without hurting the foe. `who_all` today: 80% against 76% at 0, 88% against 54% at 10+.
  - The stall table on gate2app's 900 scenarios at 2,500 iterations: decisions per battle and the share of battles with 10+ decisions that don't hurt the foe (network 11%, rollouts 3%). The scratch script becomes a `benchmarks.run` section.
  - The arena: the candidate against the current best and against `who_all`, on the whole contested set (2,700), paired, at 2,500 iterations per decision. Same widths means the same leaf cost, so an iteration count is equal time. Wall clock only when widths differ, and then the arena runs alone. About 30 minutes per arm.
- **8d. Keep rule and Gate 3.**
  - A night of data adds about 0.35 of a doubling, and a doubling is worth about +0.016 in play, so volume alone moves the arena about +0.006, under its ±0.017. A significance test per generation would reject real gains.
  - Keep the candidate when its paired value against the current best is above 0 and its stall share and on-policy calibration aren't worse. Every generation's data is kept, also a rejected candidate's (the current best played it).
  - **Gate 3:** stop when the best model isn't significantly ahead (95% CI) of the best of two generations before, checked from generation 2 on. It replaces "two generations in a row fail to improve", which can't be measured at this effect size.
- **8e. `NeuralNetwork/loop.py`.** Generation k: data with the current best (`--hours`, default 7), train, checks, keep or not, then a report in `.nn_data/loop/gen<k>/` and a line in `docs/NN_MEASUREMENTS.md`. It holds the PC awake and resumes at the stage it stopped. One generation per night.
- **Open (your call):**
  - One night per generation (recommended), or longer ones.
  - The keep rule and Gate 3 above.
  - Fixed iteration counts for model-against-model arenas.
  - A wider network once the data passes about 20M states: 32/64/128's train loss stopped falling at 7M (0.430 at 50%, 0.435 at 100%), and 48/96/192 overfit then.
  - Gate 2 at the app's length (10 s, 6.6 hours) only at the end, before shipping.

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

- **Long-horizon plans such as PP stalling (added 2026-11-15).** Rollouts never stall on purpose, search at 1000 iterations sees a few turns, and data only teaches what search plays and wins. The encoder already has `pp_ratio` and `no_pp` for both sides. Best after Stage A, before or alongside Step 8:
  1. **Depth caps.** `rollout_arr`'s 100 steps and `arena.MAX_DECISIONS`' 300 count a cut-off battle as a loss (`evaluate_terminal` returns `win` 0, `KNOWN_GAPS.md`), so a long stall is labelled a loss. Raise them, or score a cut-off another way. Needed whatever else is done.
  2. **A stall test set.** A handful of positions where stalling is the right play (a foe low on PP, a wall the foe can't hurt), checked every generation. Overall win rate won't show it, since stall fights are rare.
  3. **Curriculum.** Scenarios that start from stall-favoured states, a share of the data, so winning examples reach the network without search having to stumble on them.
  4. **Features, not rules.** Inputs that make the pattern easy to see (the foe's total PP left, turns until Struggle). Hand-written preferences in rollouts stay off (Design decisions). A feature change needs a retrain, not new data.
  5. **Step 10's policy head and PUCT** are what let search spend iterations deep along a promising line, and so reach plans of 20 turns or more.

## Risks

- **One network from level 5 to 78.** The plan's sizes and data estimates came from four fights at level 12-18. The whole game has 505 species, 467 moves, weather, hazards, set-up and held items, so it may need a wider network and far more data than Stage A suggests. Stage B's gates per split are there to show it.
- **What a late fight costs** was measured in Step 2: about the same as an early one per iteration and per battle. This risk is closed.
- **Sampler versus your real teams.** TM moves can't be drawn and the availability table is a judgement call. Report the bench set by trainer, and add real teams from the box.
- **Engine changes make a model stale.** The engine is complete, so this now means bug fixes rather than new moves. Retraining must stay one command. Layout mismatches refuse to load and engine changes warn.
- **It may simply not win.** In the early fights rollouts plus search already win 93-99% of both Roark fights at about 2 s per decision. The gates exist so that gets found out early.
