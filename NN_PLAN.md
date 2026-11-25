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
| 6    | Training, offline check (Gate 1)                  | [x]    |
| 7    | Search integration, full-battle check (Gate 2)    | [x]    |
| 8    | Improvement loop (Gate 3)                         | [x]    |
| 9    | Ship: backend, UI, installer, docs                | [x]    |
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

### Step 8: done (2026-11-23)

`python -m NeuralNetwork.loop` runs a generation a night, unattended: data from the current best's search (`make_data search --model`, shard format 3 with `q`), training from scratch on every folder so far, an arena of 13,500 contested scenarios at 2,500 iterations per decision, the keep rule and Gate 3 (`loop.keep_rule`, `loop.gate3`), and a report in `.nn_data/loop/gen<k>/`. Three generations: `loop_gen1` kept (+0.014 ± 0.008 against `who_all`), `loop_gen2` not, `loop_gen3` kept (+0.005 ± 0.008 against `loop_gen1`), then Gate 3 stopped the loop. **Best: `loop_gen3`.** Notes in `docs/NN_LOG.md` (sections 8a-8g, which comments in the code cite as "NN_PLAN 8g" and so on), tables in `docs/NN_MEASUREMENTS.md`.

What later steps must know:

- The gain came in generation 1: stalls 10.2% to 7.8%, and the error of its estimates on its own play 11.8 points to 3.8. After it the estimates kept getting more honest (`loop_gen3` 1.4 points), but the play moved only inside the arena's ±0.008.
- Tried and lost, so not again without a new reason: newer data weighted up (`make_model train --weights`), training without the rollout-search base (a tie), and 48/96/192 on 21.6M states (no gain offline; its weights stay in `.nn_data/models/loop_gen3_w48` as the record).
- Gate 1 on the base's held-out rows (rollout-search positions) is reported, not gated, and `loop_gen3` passes 2 of 10 there. On its own play, which is what the app shows, it's within 1.4 points.
- `loop_gen3` again: `make_model train --data search_all_1000 loop_gen1 loop_gen2 loop_gen3 --name <name>`, about 45 minutes. `loop --compare A B` (`A@N`: N iterations per decision) plays models against each other on the arena set, cached per model in `.nn_data/loop/arena/`.
- Gate 2 at the app's length (10 s): passed on 2026-11-23, see Step 9.

### Step 9: done (2026-11-23)

The network is the app's evaluator, with no switch and nothing on screen saying which one runs (your call: rollouts were the placeholder). `backend/main.py` loads `NeuralNetwork/data/loop_gen3.npz` (`APP_MODEL`) and falls back to rollouts with the reason in the backend log. **Gate 2 at the app's length (10 s, 900 contested scenarios): passed**, +0.052 ± 0.031 over rollouts, all of it fewer deaths. The installer builds with the network and without the test sets. Notes in `docs/NN_LOG.md`, tables in `docs/NN_MEASUREMENTS.md`.

What later steps must know:

- Another model ships by copying its `value.npz` to `NeuralNetwork/data/<name>.npz` and setting `APP_MODEL` (CLAUDE.md, Commands). `benchmarks/gate2.py`'s `MODEL` is separate.
- Wins at 10 s are -2.1 ± 3.2 points against rollouts (Volkner -11 ± 10, the split to look at first), and `loop_gen3` isn't measurably ahead of `who_all` there (-0.007 ± 0.037): 900 battles can't see a gain of 0.02.
- Stalls are 6.6% of its battles at 10 s (rollouts 2.0%) and still lose more.
- The worth computation still searches with rollouts (`KNOWN_GAPS.md`).
- Anything the backend imports has to be in `build_python.py`'s `RUNTIME`, `NeuralNetwork/arena.py`'s imports included (`SearchEngine/worth.py` and `sets.py` import it).

### Step 10: policy head, PUCT and Gate 4

Broken down 2026-11-23 (your call) after the measurements in `docs/NN_MEASUREMENTS.md` (Step 10, before building). The stored visit shares can't be the target: the data search spreads them almost evenly (the best action 24%, an even split 17%). The stored `q` can, with the limits below. Each sub-step can be the last, and each ends with your call.

**(your call, 2026-11-23) What it's for: hard positions where the action matters.** Not lost, not won, and not which attack gets the KO, but attack or status move, when to switch and to whom. The measurements agree: positions where the kind of action matters are 31% of decisions and 85% of what today's search loses at 2,500 iterations. On them the stored 1,000-iteration `q` picks the wrong kind 7% of the time when an attack is best, 23% when a status move is and 41% when a switch is, so it teaches switches worst.

**A hard position:** a turn decision, best value 0.05 to 0.95, where a tempting pick loses 0.02 or more by long searches (your call: 0.02). The tempting picks are the network looking one move ahead and the hardest-hitting attack, neither of them a search, so no arm is favoured. **(your call, 2026-11-23) Every action counts by its own value, the attacks too:** Explosion, U-turn, Rollout, multi-hit moves, secondary effects and immunities are strategic choices. Two attacks with the same KO have the same value, so picking between them costs nothing anyway. Of the 480 measured positions 110 are hard, they hold 72% of what today's search loses, and in 23 of the 45 where an attack is best it isn't the hardest-hitting one.

**10a. Decision set (built 2026-11-23).** `NeuralNetwork/decisions.py` and `python -m NeuralNetwork.make_decisions make|score`. Hard positions from held-out battles (`trainset.is_val`), one per battle, 350 for each kind of best action (attack, status move, switch), and 450 obvious ones, so breaking the easy decisions shows. The reference is the mean of 4 searches of 40,000 iterations (2 at `TREE_C` 0.3, 2 at 0.1, so neither judges alone), and both `TREE_C` have to agree for a position to count as hard or obvious. Each half still leans towards its own `TREE_C` (`docs/NN_MEASUREMENTS.md`, Step 10a), so a small gain is scored against each half too. Kept in `.nn_data/decisions/` with a layout hash, like the shards. Every later sub-step is scored on it first: value lost and mistakes (picks that lose 0.02 or more), by kind and by hard or obvious. About an hour to make, about a minute per arm after. Made 2026-11-23: 1,050 hard, 450 obvious, from 4,723 candidates.

**10b. `TREE_C` and PUCT without a policy.** Arms on the decision set, then the best of each on the 13,500 arena scenarios (about an hour per arm, ± 0.008):

- `TREE_C` 0.1 and 0.05 (0.3 was tuned for rollouts, never for the network). Needs no search code. First scores (2026-11-23): at 2,500 iterations both save about 0.011 of the 0.026 today loses on the hard positions, the most on switches. At 10,000 neither is clearly better, and the app searches about 150,000 in 10 s, so a value for the app isn't decided by these.
- **Built 2026-11-23:** `best_slot_puct` next to `best_slot`, `PUCT_C` in `SearchEngine/models.py`, 0 (off) by default, below the root only: the root keeps UCB, so every action on screen keeps its visits. Every action has the same prior, an untried action starts at its node's mean instead of being tried once, and an iteration stops at a new node. Rollout searches don't change. With it off the seeded trees are identical to before. Scores (`docs/NN_MEASUREMENTS.md`, Step 10b): about as good as a lower `TREE_C`, not better. PUCT 1 keeps today's spread and is level with today at 10,000 by the 0.3 reference, 0.6 gains more at 2,500, 0.3 leans on early luck and falls behind at 10,000.
- A winner is checked again at about 150,000 iterations, the app's 10 s, before asking to change a value (your call, 2026-11-23). On part of the decision set, with references longer than 40,000.
- **Arena and the app's length, 2026-11-24** (`docs/NN_MEASUREMENTS.md`): at 2,500 iterations PUCT 1 gains +0.012 and PUCT 0.6 +0.019 (± 0.008), mostly fewer deaths and stalls. At 150,000 the order turns round: PUCT 1 is level with today, PUCT 0.6 and `TREE_C` 0.1 lose about 0.005 and make more big mistakes, which fits the exploration concern below (**corrected the same day:** that is by reference searches, and playing the disputed positions out doesn't confirm it, see Step 10c in `docs/NN_MEASUREMENTS.md`). So nothing here is a reason to change the app's value, and nothing has been changed (your call, 2026-11-24: leave it, PUCT 1 is the base for 10d).
- **(your concern, 2026-11-23) Exploration.** A lower `TREE_C` can stop trying a line too early, and battles have a lot of luck, so there isn't one right strategy, and the training shouldn't lean on a few. Proposed: big mistakes (0.10 or more lost) are judged as well as the average, and the data search keeps 0.3 whatever the app uses.

**10c. Policy data and head.**

- **Data made 2026-11-24** (`.nn_data/policy_10k`, your OK): one qualifying row per training battle of `loop_gen1` to `loop_gen3`, searched at 10,000 iterations with `loop_gen3` and UCB 0.3, the decision set's battles left out. 409,000 positions: a power cut ended it about half an hour early, and it can resume.
- Data: candidate positions from the loop's training battles (best `q` 0.05 to 0.95, actions at least 0.05 apart: about 42% of rows; hard ones by 10a's rule weigh more), searched again at about 10,000 iterations, about 50k positions an hour. No battle is played on from them, since the target is each action's value there. The `q` rows of `loop_gen1` to `loop_gen3` (11.6M) are a second source, weighted by how much the action matters. The value network's data stays as it is: it has to score lost and won positions too.
- **Tried 2026-11-24** (`docs/NN_MEASUREMENTS.md`, Step 10c, prototypes outside the repo): a head on the frozen network fails the check (0.0388 lost, the one-move look 0.0317). The encoder is missing what the foe does to my bench: with it 0.0349 frozen, and 0.0305 with the whole network trained on the stored rows first. In the search the frozen head with it gains +0.0195 ± 0.0128 over PUCT 1 in the arena at 2,500 iterations, nothing at 10,000, and by the reference searches it's behind today at 150,000. Played out in real battles that last part isn't confirmed: on the 102 positions where the long searches disagree the policy's picks are +0.0089 ± 0.0110 against today's, where the references say -0.023.
- **Head built 2026-11-24 (your call):** frozen `loop_gen3` plus the foe damage inputs, which only the head reads (`POLICY_NAMES`, `policy_feats` in `models.py`; `encode` and its hash don't change). `weights.py` takes the head's parameters as optional, so a file without them loads as before and its values stay bit for bit. `inference.leaf_policy` gives the leaf's value and the priors in one call. `python -m NeuralNetwork.make_policy data|train|check`: `policy_data.py` (the data, resumes where `policy_10k` stopped), `train_policy.py` (a few minutes for all 409,000 positions). `.nn_data/models/loop_gen3_policy`: 0.0340 lost on the held-out positions, 0.0469 in the decision set's natural mix (the one-move look 0.0453: better on attacks, worse on status moves and switches), +23% on a leaf against the 15% limit, about 10% of an iteration. Not in the search yet, that's 10d.
- **Value network sped up 2026-11-24 (your call, before 10d):** 75 to 94% of what the forward multiplies is 0, so `inference.py` keeps its layers by column and skips those inputs. A leaf went from 23.6 to 14.3 µs, with the policy from 29.1 to 19.6, so the policy now costs less than a leaf did without it (+37% on the faster leaf). Values move by at most 0.0000013, no policy pick changed on 1,500 positions, the search runs about 20% more iterations a second. Battles cached before don't replay exactly, but stay comparable.
- Head: logits over `ACTION_ORDER`'s 11 slots, moves from their move encoding, switches from that Pokemon's, with the hidden layer, masked by `valid_action_mask`. Target: softmax of the actions' values over a temperature. First on `loop_gen3` frozen, so its values stay identical. Joint training only if frozen falls short.
- Check on the decision set's positions in their natural mix (the hard ones are chosen by where the one-move look fails): clearly better than the one-move look, switches above all, at most 15% on a leaf's cost. Otherwise look for why and how to do better before giving up (your call, 2026-11-24: a policy should be able to beat plain UCB if it's done right).

**10d. Gate 4.** `Node` gets a `priors` slot, filled by the leaf's forward. Policy PUCT against the best arm without a policy, PUCT 1 (your call, 2026-11-24), at 0.1 s per decision on the 13,500 arena scenarios (about 40 minutes per arm). It passes when the 95% CI is above 0, the decision set doesn't get worse on any kind, and it isn't behind PUCT 1 at 12,500 iterations on the 4,500 scenarios (your call, 2026-11-24, in place of not behind today at 150,000: the references that judged it weren't confirmed by play-outs, and the app's 10 s isn't tested in full battles). Otherwise it stays off. A 10 s run (`gate2app`) is reported, not gated.

- **Built 2026-11-24 (your call):** `Node.priors`, filled by `_evaluate_leaf(state, net, node)` through `leaf_policy`, `best_slot_policy`, and `PRIOR_EVEN` in `SearchEngine/models.py`: the share of the prior spread evenly, 1.0 (no policy) by default, 0.25 in the gate. The root stays UCB, and a node without priors counts as even. The app and the data search don't use it: the backend calls `_evaluate_leaf` without the node. `--compare` and `make_decisions` take `even=`, which needs a network with a head.
- **Gate 4: passed 2026-11-25** (`docs/NN_MEASUREMENTS.md`, Step 10d). At 0.1 s the policy is +0.0213 ± 0.0076 over PUCT 1 and +0.0386 ± 0.0076 over today (13,500 scenarios). The decision set is better on every kind (hard 0.0155 lost, PUCT 1 0.0223, today 0.0265). At 12,500 iterations it isn't behind PUCT 1 (+0.0062 ± 0.0126), but the lead is no longer measurable there, so what it buys is mostly speed: at 0.1 s it plays as well as PUCT 1 at 12,500 iterations (-0.0036 ± 0.0128), in 1.3 s of search a fight against 7.0.
- **In the app 2026-11-25 (your call):** `APP_MODEL` is `loop_gen3_policy`, and the app's battle search uses the policy when its network has a head: `_select_expand_puct` at `APP_PUCT_C` 1 and `APP_PRIOR_EVEN` 0.25 (`SearchEngine/models.py`), `_policy_leaf`. They're apart from `PUCT_C` and `PRIOR_EVEN`, which every search reads, so the worth computation, the set table, the data search and the rollout fallback stay on UCB. A model without a head still loads and searches with UCB. In three searches of 150,000 the policy ran 13 to 19% fewer iterations a second than today and took 40% less to 96% more memory an iteration, by fight.
- **Next (your call, 2026-11-25): a stop rule for a settled pick**, its own plan. Today's rule fires in 5 or 6 of 40 fights, no sooner with the policy, so the time the policy saves only shows when you press Stop.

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
