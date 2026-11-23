# Neural network: log of finished steps

Moved out of `NN_PLAN.md` on 2026-11-14 to keep it short. The text of each section is unchanged. Read this when you need to know why something was decided or how it was measured.

- **Design decisions, original text**: the reasoning and numbers behind each decision. The current list is the short one in `NN_PLAN.md`; when the two differ, that one wins.
- **Step 1**, **Step 1a** and **Step 1b**: what landed and what was measured.
- **Discoveries**: the sheet's errors. Its last five entries are tracked in `KNOWN_GAPS.md`, which has the current wording.

Read with this in mind:

- "This file", "the first table of this file" and "the tables above" mean the measurement tables, now in `docs/NN_MEASUREMENTS.md`.
- "CLAUDE.md, Known gaps" is now `KNOWN_GAPS.md`.
- `DataBase/import_learnsets.py` (Step 1) was removed in commit ecd4903. `PkDB.json`'s learnsets are edited by hand now.
- Step 1a's "the app runs at least 5000 iterations" is no longer true: the app runs until 30,000 visits on a finished path (`docs/ENGINE_NOTES.md`, Search details).

## Design decisions, original text (2026-11-05 and 2026-11-06)

- **2026-11-05 (your call): `heuristic_prob` stays 0.48.** Rollouts keep real randomness, so results improve in quality and aren't shaped by your own view of the game, which is what the heuristic encodes. Every comparison in this plan is against today's rollouts. Don't propose raising it or adding hand-written preferences to strengthen the search. A network fits this: its values are learned from search results, and Step 8's loop reduces the rollouts' share further.
- **2026-11-05 (your call): the Renegade Platinum sheet is the source of truth for game data, Complete version.** That's the COM line in its DEX tab (OLD is vanilla, CLA is the Classic patch; 129 species differ between CLA and COM on stats).
- **2026-11-05: the value head outputs a distribution, not a mean.** Seven classes: loss, or win with 0-5 *more* deaths. `_backprop` fills the histogram that `cvar_from_hist` reads, and a mean would erase the tail CVaR exists to penalize. `value`, `win` and `dead` are computed at run time from the classes with `evaluate_terminal`'s formula (current turn for the small turn penalty), so changing its numbers, `risk_lambda` or `alpha` needs no retraining. Classes that can't happen given who is alive get masked.
- **2026-11-05: backprop adds the whole distribution to the histogram** instead of sampling one outcome, which avoids putting sampling noise back. `stats` is already float and `cvar_from_hist` handles fractional counts. `Node.wins` and `Node.dead` become floats, and the serializer already sends them as plain numbers.
- **2026-11-06 (your call): CVaR is out of the search, which changes the two decisions above.** There's no histogram to fill and no tail to keep. The 7 classes still have a job: `win` and `dead` come from them, and changing `evaluate_terminal`'s numbers still needs no retraining. So they stay for now, and `_backprop` takes the value computed from the classes, with `wins` and `dead` as fractions. Look at this again at Step 6, since a value per Pokemon (CLAUDE.md, Known gaps) would change what the classes have to say.
- **2026-11-05: inference is hand-written njit, no torch or ONNX at run time.** Measured 7-12 µs against 109 µs for torch on the CPU and about 400 µs through the GPU, nothing added to the installer, no RNG, and single-leaf calls suit a single-threaded search. Weights are one flat `float32` array passed as an argument, like `battle_array`. Never a module global: Numba freezes globals into compiled code and its cache doesn't see them. Kernels need `@njit(fastmath=True)` (10x, measured) and must slice before the inner loop (`row = w[a:b]`, then `row[j]`). An index with an unknown offset (`w[off + i * n + j]`) keeps Numba's negative-index check in the loop and stops vectorization: one 128x128 layer took 12 µs that way against 0.7 µs sliced.
- **2026-11-05: shared encoders, about 64k parameters** (DeepSets style). Move features go through a move encoder and are pooled per Pokemon; Pokemon features plus that pool go through a Pokemon encoder; my active, foe active, my bench mean, foe bench mean and field features go through 2 hidden layers to the 7 classes. Candidate sizes: move 56→32, Pokemon 104→64, then 296→128→128→7. Bench order means nothing and teams are 1-6 Pokemon, so a flat MLP would have 10x the parameters and need far more data. A wider network is affordable now (230k parameters costs 30 µs), so it's an arena arm if Gate 1 or 2 asks for more capacity.
- **2026-11-05: the encoder gets engine-computed matchups.** Damage as % of HP for my moves against the foe's active and the reverse, using the helpers `rollout_pref` already uses (`effective_weather`, `normalized_type`, `ohko_fails`) with a fixed roll so encoding draws no RNG. At 76 ns per calc the network doesn't have to relearn the type chart.
- **2026-11-05: move, ability and item ids become embeddings through a name vocabulary stored in the weights file**, remapped at load, so alphabetical id shifts don't break a model.
- **2026-11-05: a coverage table stops the rot.** Every `Pok`, `Move`, `Flags`, `Sec`, `Item` and `Field` name and every `VolStatus`, `VolStatus2` and `SideCondition` bit is listed as encoded or deliberately ignored, and a test fails on any unlisted name. This adds one line to the checklist for new moves.
- **2026-11-05 (your call): training uses the RTX 5070 Ti whenever it can, dev only**, with PyTorch from `requirements-train.txt` (`torch==2.15.0+cu132`, from the `whl/cu132` index). It is not in `RUNTIME` in `build_python.py`, and the backend never imports it. On the GPU a trainer encoding on the fly does 160k states/s on one core, against 63k on all 8 for CPU training, and data generation can keep running next to it.
- **2026-11-05 (your call): no fixed time target.** The aim is the fastest search that plays well. The seconds per decision in Step 2 and Gate 2 are measurement points, not goals, and no budget is too long or too short to try.
- **2026-11-05: benchmarks live in `benchmarks/`, outside `NeuralNetwork/`.** Step 7 adds `NeuralNetwork` to `BACKEND_DIRS`, which would ship them in the installer and put their JSON reports in the Numba cache hash, so every saved report would force a recompile.
- **2026-11-05: labels come from search-played battles.** Rollout labels are only for bringing up the pipeline, because rollouts don't value avoiding deaths.
- **2026-11-05: data is stored raw.** `battle_array` plus raw outcomes (class, not `value`) in compressed shards under `.nn_data/` (gitignored). 16.7 KB per state raw and 224-460 bytes compressed, so disk is no concern. 100k raw states take 1.6 GB of RAM, so the trainer can mix several shards at once. Encoding happens on the fly, so encoder changes don't invalidate data. Shards are stamped with a layout hash and refused on mismatch.
- **2026-11-05: data generation runs as independent single-threaded processes** with no shared tree, so the single-threaded MCTS rule stands. 8 workers, each pinned to its own physical core. It can overlap GPU training, with 7 workers and the trainer on core 0, which costs the workers 7-9%. The parent compiles to the Numba cache first, otherwise each worker pays 87 s and 1,130 MB instead of 0.8 s and 158 MB.
- **2026-11-05: rollouts stay.** They remain the default until a gate says otherwise, and the fallback when weights are missing or don't match. Nothing is removed.

## Steps

### Step 1: Renegade Platinum learnsets in PkDB

Landed 2026-11-05. To refresh: `python DataBase/import_learnsets.py` (add a CSV path if the sheet asks for a login).

Source: Google sheet "Pokemon Renegade Platinum - Documentation", id `1G3MNevhLmW1sKYluM4WT9TM1RqrTAi1c4lIdTfeU-Jg`, DEX tab, `.../export?format=csv&gid=1888238811` (worked without a login on 2026-11-05).

**Deviation:** the plan said the LEARNSETS tab, but DEX is where the COM lines live and it has that tab's errors right (see Discoveries). The two agree on 502 of 505 species.

Format, checked: 505 blocks of 40 rows, name in column 1, level and move in columns 13 and 14, between `Level Up :` and `TMs HMs :`. Typing, stats and abilities have OLD / CLA / COM lines, but learnsets have a single list per species in both tabs, so there is no version to choose. The sheet doesn't label that list as a patch.

Parser traps:

- `(!)` and `(!!)` suffixes mark changed entries.
- Invisible Unicode (U+180E and similar) marks changes, so normalize before comparing.
- The gviz endpoint blanks numeric cells in mixed columns. Use the CSV export.
- 23 species names need an alias, listed in the importer (`Nidoran ♀` → `Nidoran_f`, `Deoxys (Attack)` → `Deoxys_attack`, `Rotom (Spin)` → `Rotom_fan`, `Rotom (Cut)` → `Rotom_mow`, ...).

What landed:

- `DataBase/import_learnsets.py` adds `"learnset": [[1, "Tackle"], [5, "Vine Whip"], ...]` to each species, right before `weight`, with one `[level, move]` per line. That's the format Prettier keeps when your editor formats `PkDB.json` on save (a single entry stays inline), so saving the file changes nothing, and a test holds the importer to it. The diff only adds lines and a rerun is byte-identical. The output stays ASCII, because `DataBase/loader.py` reads with the platform encoding. It stops without writing if the layout changes, the species don't match PkDB exactly, or anything but the learnsets would change.
- Every move is kept, in MoveDB's spelling when it exists, so the data stays complete as MoveDB grows. Filtering happens in the sampler.
- Six species corrected in PkDB to their COM lines, all of which held Classic or vanilla numbers or a typo:
  - Azumarill: SpA 60 → 80
  - Sudowoodo: HP 95 → 90
  - Qwilfish: Spe 85 → 95
  - Delibird: HP 65 → 45
  - Mothim: Atk 94 → 70, SpA 94 → 110, Spe 66 → 100
  - Cresselia: Def 110 → 120, SpD 120 → 130
- All 505 species were checked against their COM lines for typing, stats and abilities. Everything else matches apart from the items under Discoveries.
- Tests in `test_database.py`: all species have a learnset in level order within 1-100, moves the engine has use MoveDB's exact spelling, the six stat fixes, the parser traps, the importer failing on a bad cell, and the line insertion.

Coverage: 456 distinct level-up moves, 221 in MoveDB (every MoveDB move but Struggle). Entries not in MoveDB: 13% at level 16 or below (150 moves, led by Ancient Power, Ominous Wind, Thunder Fang, Ice Fang, Poison Gas), 15% at 20 or below, 24% at 30 or below. At level 16 or below, 501 of 505 species have 2+ usable moves and 498 have a damaging one. Ditto and Smeargle have none usable. Metapod, Kakuna, Abra, Silcoon and Cascoon have only status moves.

Checks: `pytest` 1813 passed, `pytest -m jit` 9 passed, golden snapshots unchanged. `/pokemon-data` keeps its shape because it picks its fields by name.

### Step 1a: values for `best_action`

**Decided 2026-11-06: `c` 0.3, `ROOT_C` 1.2, CVaR removed from the code** (see Decision at the end of this step). `tuning` now only tries `(c, root c)` pairs. The tables below came from the code in `benchmarks/results/2026-11-06_tuning_with_cvar.patch`, applied on commit 2b82d54, along with its sections `tuningarms`, `tuningfinal`, `tuningstop` and `tuningfresh`.

Added 2026-11-06. **Needs benchmark, on the home PC:**

```
python -m benchmarks.run tuning --smoke
python -m benchmarks.run tuning
```

The first command only checks that it runs. The second takes about 2.5 hours, keeps the PC awake while it runs, and saves its report to `benchmarks/results/` after each stage, so a crash keeps what was measured. It changes no defaults.

`c`, `risk_lambda` and `alpha` were chosen by trying 2-3 values by eye, before most of the engine existed, so they need real values. It comes before Step 1b and Step 2 so every later baseline uses them. `N_BINS`, `prune_dominated`'s values and the stop rule stay out of this step.

**Why.** In a real fight against Dawn 1-P the app recommended a move with about a 6% chance of a needless death. The exact team isn't known (IVs and nature weren't saved), so these positions use Eevee 9 and Chimchar 9 with level-up moves and 15 IVs. None of this has been checked against that exact position.

Picks and deaths don't depend on the machine, so these came from short runs on the i5. With 5-10 searches per cell they show direction, not exact rates. Deaths are per battle, with the first move forced and search playing the rest, 150 battles at 2000 iterations per decision:

| Position                  | Move that risks it | Its deaths    | Other move | Its deaths    | Today's values pick |
| ------------------------- | ------------------ | ------------- | ---------- | ------------- | ------------------- |
| Eevee 9/30, foe 9/31      | Covet              | 0.060 ± 0.038 | Switch     | 0.000         | Covet, 98% of visits |
| Eevee 15/30, foe 9/31     | Covet              | 0.060 ± 0.038 | Switch     | 0.000         | Covet, 98% of visits |
| Eevee 15/30, foe 31/31    | Sand Attack        | 0.073 ± 0.042 | Switch     | 0.000         | Sand Attack, 98%    |
| Chimchar 11/28, foe 18/31 | Ember              | 0.027 ± 0.026 | Switch     | 0.180 ± 0.061 | Ember, 99% (correct) |

Battles started at full HP looked fine: 80 battles, 0 deaths, and no needless risk in 286 decisions. It only showed up in positions set up with a Pokemon already damaged, as after an earlier fight: 15 of 48 were flagged by one-turn death rate, and the table holds the ones checked by playing them out. The last row matters as much as the others: a switch can be safe this turn and still worse overall, so any new values have to keep picking Ember there.

**Cause.** `best_slot` reads CVaR from the action's histogram, which counts every visit: random rollout moves and the bad lines being explored below that action, not only good play. So a safe action that needs follow-up moves reads as risky until it has been searched, and the penalty stops it from being searched. At Eevee 9/30:

| Action | Reads mean | Reads CVaR | Penalty at λ 0.3 | Real value | Visits |
| ------ | ---------- | ---------- | ---------------- | ---------- | ------ |
| Covet  | 0.974      | 0.787      | 0.056            | 0.973      | 98%    |
| Switch | 0.843      | 0.374      | 0.141            | 0.999      | 1%     |

The penalty lands hardest on the safe move, so here the risk term causes the risk. More search doesn't help: 100,000 iterations with no stop rule still gave Covet 99.8% of visits. The picks change fastest at low λ:

| Picks of the right move, of 10 | λ 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
| ------------------------------ | --- | ---- | --- | ---- | --- | --- |
| Eevee 9/30, foe 9/31           | 9   | 4    | 0   | 0    | 0   | 0   |
| Eevee 15/30, foe 31/31         | 8   | 6    | 4   | 2    | 2   | 0   |
| Chimchar 11/28, foe 18/31      | 10  | 10   | 10  | 10   | 10  | 10  |

Also measured:

- **λ of 1 or more breaks the search.** For actions with equal CVaR the score is `(1-λ)·avg + λ·cvar`, so at 1 the mean cancels (visits split exactly 20.0% across 5 actions) and above 1 the worse action scores higher. The sweep stays below 1.
- **CVaR can't separate actions early in a hard fight.** At the start of Roark good, Roark weak and Barry 2-P, 76-100% of each root action's results land in the lowest bin at 5000 iterations, so all of them read CVaR 0.083 at any α up to 0.15.
- **`c` alone didn't fix it.** With λ 0.3, no `c` from 0.1 to 1.4 got more than 1 of 5 right picks on these positions, and 0.1 lost the right pick where staying in is correct.
- **`evaluate_terminal` needs no change for this.** At λ 0 the current price of a death was enough to pick the safe move. Its numbers are arbitrary, but they follow the intent: try not to lose a Pokemon, and if one must go, don't add more deaths or a wipe.

**What the section does.** `benchmarks/tuning.py`, seeds fixed:

1. Plays both first moves of 7 positions to the end, 300 battles each, to check the right answers again: the 4 above and 3 where only a crit kills.
2. Scores 34 sets on those positions, 20 searches each, under the backend's loop and stop rule.
3. Plays the best 9 and today's values in full battles at 1000 iterations per decision: Roark good, Roark weak, Barry 2-P, 300 battles each.
4. Plays the best 3 and today's values the same way at 5000.

**Choosing.** Fewest deaths per win among sets whose win rate isn't significantly below today's. If none clearly beats today's, the values stay. Write the tables here and wait for your call. Then, with your OK:

- Change the defaults in `Node.best_action`. Check whether `tests/test_search.py` needs anything, though it asserts no tuning values.
- Run `pytest` and `pytest -m jit`. Golden snapshots must not move, since they don't use the search.
- Run `python -m benchmarks.run quality quality25k --long` and update the win-rate tables above, since every number there used the old values.

**If no set fixes the positions without losing wins,** the cause is the formula and not its values. Options, each an architecture decision for your OK: search by the mean alone and use CVaR only to choose the final action; or a larger `c` at the root only, so every first move gets enough visits for its histogram to mean something. Either would be tried as extra arms in this same section.

**Bring back:** the report's `.md` file, and whether the cause above matches what you suspected in the real fight.

**Your read of the real fight (2026-11-06):** even a switch risks a crit, so the search took the line where a crit kills because it has fewer turns and the turn penalty rewards that, and every Pokemon is worth the same. On these positions the numbers don't support the turn penalty part. A turn costs 0.0005 and a first death 0.43, so a death costs as much as 860 turns. At Eevee 9/30 the real values already put the switch ahead, 0.999 against Covet's 0.973, and the switch had 0 deaths in 300 battles. The search misread it at 0.843, and with `evaluate_terminal` unchanged the picks went from 0/20 to 20/20. The real fight's exact team isn't known, so this doesn't rule it out there. The other part holds: `evaluate_terminal` only counts deaths, so all Pokemon cost the same (CLAUDE.md, Known gaps).

**Results, 2026-11-06, on the 7800X3D.** Full tables are in `benchmarks/results/2026-11-06_1309.md` (`tuning`, 84 minutes, not the 2.5 hours estimated) and `2026-11-06_1434.md` (`tuningarms`, 60 minutes). `tuningarms` is the two extra arms above, with your OK, plus a finer `c` grid. Today's values played the same numbers through both code paths, so the tables can be compared directly.

The right answers held up. In all 7 positions the right first move had fewer deaths when played out, 300 battles each:

| Position                  | Right move's deaths | Tempting move's deaths |
| ------------------------- | ------------------- | ---------------------- |
| Eevee 9/30, foe 9/31      | 0.000               | 0.053 ± 0.025          |
| Eevee 15/30, foe 9/31     | 0.000               | 0.053 ± 0.025          |
| Eevee 15/30, foe 31/31    | 0.000               | 0.070 ± 0.029          |
| Chimchar 11/28, foe 18/31 | 0.033 ± 0.020       | 0.180 ± 0.043          |
| Crit, Quick Attack first  | 0.000               | 0.070 ± 0.029          |
| Crit, immune switch       | 0.000               | 0.070 ± 0.029          |
| Crit, Roark behind        | 0.067 ± 0.028       | 0.663 ± 0.053          |

Right picks, 20 searches per position, under the backend's stop rule. The other four positions are 18-20 of 20 for every set here except those with `c` 0.2, so the Eevee columns decide:

| Values                         | Eevee 9/30 | Eevee 15/30, foe 9 | Eevee 15/30, foe 31 | All 7 |
| ------------------------------ | ---------- | ------------------ | ------------------- | ----- |
| Today: c 0.42, λ 0.3, α 0.15   | 0/20       | 0/20               | 0/20                | 56%   |
| c 0.2, λ 0                     | 4/20       | 4/20               | 10/20               | 64%   |
| c 0.3, λ 0                     | 16/20      | 15/20              | 12/20               | 86%   |
| c 0.35, λ 0                    | 16/20      | 16/20              | 17/20               | 91%   |
| c 0.42, λ 0                    | 17/20      | 15/20              | 17/20               | 92%   |
| c 0.5, λ 0                     | 14/20      | 16/20              | 19/20               | 92%   |
| c 0.55, λ 0                    | 16/20      | 12/20              | 19/20               | 91%   |
| c 0.6, λ 0                     | 1/20       | 1/20               | 20/20               | 73%   |
| c 0.8, λ 0                     | 0/20       | 0/20               | 19/20               | 71%   |
| c 0.42, λ 0.05                 | 9/20       | 4/20               | 16/20               | 77%   |
| c 0.42, λ 0.1, α 0.5           | 13/20      | 14/20              | 14/20               | 85%   |
| c 0.2, λ 0, root c 0.6         | 20/20      | 20/20              | 16/20               | 95%   |
| c 0.3, λ 0, root c 0.6         | 20/20      | 20/20              | 17/20               | 97%   |
| c 0.3, λ 0, root c 1.2         | 20/20      | 20/20              | 18/20               | 99%   |
| c 0.42, λ 0, root c 0.6        | 20/20      | 20/20              | 20/20               | 100%  |
| c 0.42, λ 0, root c 0.8        | 20/20      | 20/20              | 20/20               | 99%   |
| c 0.42, λ 0.1, root c 0.8      | 20/20      | 20/20              | 18/20               | 99%   |
| c 0.42, λ 0.3, root c 1.2      | 20/20      | 20/20              | 17/20               | 98%   |

- A root `c` above the tree's `c` gives 20/20 on both foe 9/31 positions for every value tried, even at today's λ 0.3. With one `c` for the whole tree, plain λ 0 drops sharply between `c` 0.55 and 0.6 on those same two. That fits this reading: a high `c` below the root puts exploration noise into the means of a line that needs follow-up moves, and a low `c` at the root never gives that line enough visits. Not measured directly.
- Searching by the mean and using CVaR only for the final choice changed no count at any final λ (0.1, 0.3, 0.6), so it tied with plain λ 0 and never reached the battles.
- α moves the picks a lot, with no clear pattern: at `c` 0.42, λ 0.3 on the Eevee columns, α 0.05 gives 0/20, 0/20, 20/20, α 0.15 gives 0/20, 0/20, 0/20 and α 0.5 gives 10/20, 6/20, 15/20. The histogram has only 6 bins, which may be why. Not measured.

Full battles, 300 each, same seeds. Win, deaths per win, value:

| 5000 iterations per decision | Roark good        | Roark weak        | Barry 2-P         |
| ---------------------------- | ----------------- | ----------------- | ----------------- |
| Today: c 0.42, λ 0.3, α 0.15 | 98.7%, 0.54, 0.804 | 77.3%, 3.87, 0.209 | 51.3%, 1.77, 0.253 |
| c 0.42, λ 0                  | 98.7%, 0.36, 0.857 | 79.3%, 3.86, 0.215 | 51.7%, 1.79, 0.254 |
| c 0.42, λ 0.05               | 98.7%, 0.39, 0.851 | 78.0%, 3.80, 0.216 | 47.0%, 1.67, 0.245 |
| c 0.42, λ 0.1, α 0.3         | 98.7%, 0.51, 0.812 | 81.0%, 3.74, 0.231 | 50.3%, 1.72, 0.254 |
| c 0.42, λ 0, root c 0.6      | 97.0%, 0.37, 0.829 | 80.3%, 3.62, 0.236 | 47.0%, 1.81, 0.231 |
| **c 0.3, λ 0, root c 1.2**   | **99.3%, 0.30, 0.884** | **79.7%, 3.42, 0.254** | **51.7%, 1.75, 0.257** |

| 1000 iterations per decision | Roark good        | Roark weak        | Barry 2-P         |
| ---------------------------- | ----------------- | ----------------- | ----------------- |
| Today: c 0.42, λ 0.3, α 0.15 | 97.7%, 1.13, 0.646 | 47.0%, 4.28, 0.107 | 46.7%, 1.70, 0.239 |
| c 0.42, λ 0                  | 98.0%, 1.00, 0.670 | 46.0%, 4.37, 0.100 | 41.0%, 1.59, 0.222 |
| c 0.3, λ 0                   | 98.3%, 0.76, 0.724 | 53.3%, 4.15, 0.129 | 37.3%, 1.74, 0.190 |
| c 0.42, λ 0, root c 0.6      | 98.3%, 0.89, 0.693 | 46.3%, 4.29, 0.105 | 43.7%, 1.68, 0.223 |
| **c 0.3, λ 0, root c 1.2**   | **99.0%, 0.73, 0.748** | **42.7%, 4.20, 0.101** | **45.3%, 1.62, 0.236** |

`c` 0.3, λ 0, root `c` 1.2 has the highest value in all three fights in this 5000 table, and is at least as good as today's in every cell there. No win rate there differs significantly from today's. At 1000 its Roark weak win rate is lower (42.7% vs 47.0%, not significant). In the two hard fights the 95% CIs are about ±5%, so wins can't separate these sets; value and deaths per win are what moved. Plain `c` 0.3, λ 0 does lose Barry 2-P significantly at 1000 (37.3%), and the root `c` brings it back to 45.3%.

**Final checks.** `tuningfinal` (136 minutes, `2026-11-06_1537.md`), `tuningstop` (6.5 minutes, `2026-11-06_1756.md`) and `tuningfresh` (41 minutes, `2026-11-06_1806.md`). On the same seeds, today's values played the same numbers again.

Neighbours of the best arm, and the two sets that keep CVaR in the search. Right picks as above, then full battles at 5000, 300 each, same seeds. Win, deaths per win, value:

| Values                       | Picks | Roark good             | Roark weak             | Barry 2-P              |
| ---------------------------- | ----- | ---------------------- | ---------------------- | ---------------------- |
| Today: c 0.42, λ 0.3, α 0.15 | 56%   | 98.7%, 0.54, 0.804     | 77.3%, 3.87, 0.209     | 51.3%, 1.77, 0.253     |
| c 0.42, λ 0.3, root c 1.2    | 98%   | 98.3%, 0.52, 0.803     | 74.7%, 3.84, 0.205     | 44.0%, 1.73, 0.225     |
| c 0.3, λ 0.1, root c 1.2     | 99%   | 99.3%, 0.34, 0.869     | 78.3%, 3.45, 0.247     | 46.3%, 1.68, 0.237     |
| **c 0.3, λ 0, root c 1.2**   | 99%   | **99.3%, 0.30, 0.884** | **79.7%, 3.42, 0.254** | **51.7%, 1.75, 0.257** |
| c 0.25, λ 0, root c 1.2      | 98%   | 98.3%, 0.30, 0.870     | 80.0%, 3.37, 0.260     | 46.3%, 1.62, 0.247     |
| c 0.35, λ 0, root c 1.2      | 99%   | 98.3%, 0.38, 0.846     | 75.0%, 3.49, 0.232     | 47.3%, 1.75, 0.236     |
| c 0.3, λ 0, root c 0.8       | 96%   | 98.7%, 0.32, 0.870     | 77.7%, 3.44, 0.246     | 46.7%, 1.71, 0.236     |
| c 0.3, λ 0, root c 1.6       | 98%   | 99.0%, 0.36, 0.860     | 81.3%, 3.28, 0.270     | 53.0%, 1.67, 0.273     |

Closer to what the app runs, 100 battles each, so direction only:

| 25,000 iterations per decision | Roark good         | Roark weak         | Barry 2-P          |
| ------------------------------ | ------------------ | ------------------ | ------------------ |
| Today: c 0.42, λ 0.3, α 0.15   | 99.0%, 0.13, 0.938 | 93.0%, 3.05, 0.332 | 46.0%, 1.78, 0.226 |
| c 0.3, λ 0, root c 1.2         | 98.0%, 0.14, 0.931 | 95.0%, 2.35, 0.438 | 46.0%, 1.87, 0.225 |
| c 0.25, λ 0, root c 1.2        | 99.0%, 0.12, 0.936 | 91.0%, 2.53, 0.381 | 52.0%, 1.85, 0.255 |

On seeds that played no part in choosing, 5000, 300 each. `quality` uses the same seeds as the tuning stages, so this is the independent check:

| Fresh seeds, 5000              | Roark good         | Roark weak         | Barry 2-P          |
| ------------------------------ | ------------------ | ------------------ | ------------------ |
| Today: c 0.42, λ 0.3, α 0.15   | 98.7%, 0.50, 0.813 | 75.0%, 3.93, 0.199 | 48.3%, 1.69, 0.248 |
| c 0.3, λ 0, root c 1.2         | 99.3%, 0.28, 0.882 | 80.0%, 3.44, 0.251 | 49.7%, 1.72, 0.253 |
| c 0.3, λ 0.1, root c 1.2       | 99.3%, 0.29, 0.877 | 82.0%, 3.56, 0.249 | 51.7%, 1.75, 0.258 |

The backend's stop rule, 8 searches each, on busy workers. Iterations, searches that stopped, time, top action's share of the visits. The fights ran up to 350,000 (`BattleConfig`'s default; the UI sends 500,000 unless you change it), the positions up to 100,000:

| Where                     | Today                       | c 0.3, λ 0, root c 1.2      |
| ------------------------- | --------------------------- | --------------------------- |
| Roark good                | 200,626, 8/8, 19.8 s, 94%   | 212,188, 8/8, 19.5 s, 96%   |
| Roark weak                | 350,000, 0/8, 41.7 s, 12%   | 350,000, 0/8, 41.5 s, 12%   |
| Barry 2-P                 | 350,000, 0/8, 28.6 s, 52%   | 350,000, 0/8, 29.6 s, 55%   |
| Dallas                    | 19,376, 8/8, 0.7 s, 98%     | 26,251, 8/8, 0.8 s, 96%     |
| Eevee 9/30, foe 9/31      | 7,501, 8/8, 0.1 s, 98%      | 11,876, 8/8, 0.1 s, 61%     |
| Eevee 15/30, foe 9/31     | 7,501, 8/8, 0.1 s, 98%      | 12,501, 8/8, 0.2 s, 60%     |
| Eevee 15/30, foe 31/31    | 64,376, 6/8, 3.0 s, 97%     | 22,188, 8/8, 0.8 s, 94%     |
| Chimchar 11/28, foe 18/31 | 7,501, 8/8, 0.1 s, 99%      | 18,438, 8/8, 0.3 s, 43%     |
| Crit, Quick Attack first  | 7,501, 8/8, 0.1 s, 69%      | 15,001, 8/8, 0.2 s, 35%     |
| Crit, immune switch       | 8,438, 8/8, 0.1 s, 92%      | 20,001, 8/8, 0.3 s, 42%     |
| Crit, Roark behind        | 47,814, 8/8, 2.1 s, 98%     | 49,376, 8/8, 2.1 s, 99%     |

- **The gain held up on fresh seeds.** Against today's, Roark good deaths go from 0.50 to 0.28 and Roark weak from 3.93 to 3.44, close to the first run's 0.54 to 0.30 and 3.87 to 3.42. Value rises by about the same as well. No win rate differs significantly from today's on either seed range, and Barry 2-P stays level.
- **It's a plateau, not a lucky peak.** The six sets with a lower tree `c` and λ 0 or 0.1 show Roark good deaths of 0.30-0.38 and Roark weak deaths of 3.28-3.49. The two sets at `c` 0.42, λ 0.3 show 0.52-0.54 and 3.84-3.87, so the gap is wider than the spread inside each group. The neighbours do beat the best arm in some cells: `c` 0.25 and root `c` 1.6 have more value in Roark weak, root `c` 1.6 in Barry 2-P. By the plan's rule alone (mean deaths per win) `c` 0.25 and root `c` 1.6 come first, at 1.76 and 1.77 against 1.82, which these battle counts can't separate.
- **The root `c` alone fixes the picks but not the battles.** Today's values with only root `c` 1.2 reach 98% right picks but play like today's: value 0.803 vs 0.804 and 0.205 vs 0.209. Their Barry 2-P is lower, 44.0% vs 51.3%, not significant. λ 0 alone takes Roark good deaths from 0.54 to 0.36 but leaves Roark weak at 3.86. Adding a root `c` gives 3.62 (`c` 0.42, root `c` 0.6), and the lower `c` as well gives 3.42.
- **Nothing shows the CVaR penalty earning anything, or a small one hurting.** In the first run λ 0.1 trails λ 0 at the same `c` and root `c` in value in all three fights, by less than the neighbours differ from each other. On fresh seeds they're level: 0.877 vs 0.882, 0.249 vs 0.251, 0.258 vs 0.253. λ 0.1's Roark weak win rate on fresh seeds passes the test against today's on its own (82.0% vs 75.0%), but not over both runs (80.2% vs 76.2%), and it's one cell of many.
- **These 7 positions chose the values and also score them,** so 99% isn't a fair estimate for new positions. The fresh seeds re-check the play in the same three fights, not new positions.
- **At 25,000** the Roark good gain is gone: every set is near the ceiling, about 0.13 deaths per win. Roark weak keeps it, 3.05 to 2.35. Barry 2-P doesn't change.
- **Barry 2-P moves with nothing here.** 44-53% across these sets at 5000, 46-52% at 25,000, and 25,000 doesn't beat 5000 for today's values. This looks like a limit of the fight or of the search as a whole, not of these values. Not measured.
- **The stop rule isn't delayed where it matters.** The longest waits are unchanged: Roark good 19.8 s vs 19.5 s, and Roark weak and Barry 2-P reach the cap under both. Small positions run up to 2.5 times the iterations, 0.2 s more at most, and Eevee 15/30, foe 31/31 gets faster, 3.0 s to 0.8 s.
- **The visits look less decided on small positions.** The top action's share falls, for example 98% to 61% and 92% to 42%, so the other actions' numbers rest on more visits and the visit bars look less one-sided. It stays the right pick (table above). Under 88% at the root, `prune_dominated` also leaves the root's other actions alone. These numbers already include that.

**Decision, 2026-11-06 (your call): `c` 0.3, λ 0, root `c` 1.2, and CVaR removed from the code since it was hurting.** It's the middle of the plateau and the only one of the three leading sets played at all of 1000, 5000 and 25,000, it costs no measurable wait in the fights, and on fresh seeds it comes first by the plan's rule (mean deaths per win 1.81, λ 0.1 1.87, today's 2.04). Its one weaker cell is Roark weak at 1000 (42.7% vs 47.0%, not significant), well below what the app runs. What changed:

1. **A separate root `c`.** `ROOT_C = 1.2` in `SearchEngine/models.py`, and one line in `_select_expand`: `node.best_action(ROOT_C) if len(path) == 1 else node.best_action()`. Every search goes through it, including the backend's.
2. **CVaR is gone.** `cvar_from_hist`, `N_BINS`, the histogram columns in `stats`, `risk_lambda` and `alpha` are removed, so `best_slot` is plain UCB. The price of a death in `evaluate_terminal` is the only risk term. `quality`'s CVaR15 column stays: it only reports how the worst 15% of battles scored, and Gate 2 uses it.

**Checks.** `pytest` 1824 passed, `pytest -m jit` 9 passed, golden snapshots unchanged. The new code plays the tested set exactly: the same picks on all 140 position searches, the same iterations on all 88 stop-rule searches, and the same results in all 900 battles at 1000.

**Measured again with these values** (`2026-11-06_1923.md`, `search quality quality25k --long`, 53 minutes). Win / value, old then new. The first table of this file now holds the new numbers:

| Iterations per decision | 200                       | 1000                       | 5000                      | 25,000                    |
| ----------------------- | ------------------------- | -------------------------- | ------------------------- | ------------------------- |
| Roark, good             | 94% / 0.515, 93% / 0.549  | 98% / 0.631, 98% / 0.736   | 99% / 0.804, 99% / 0.884  | 99% / 0.930, 98% / 0.920  |
| Roark, weak             | 8% / 0.017, **2% / 0.005** | 47% / 0.106, 44% / 0.107  | 77% / 0.209, 80% / 0.254  | 93% / 0.327, 94% / 0.435  |
| Barry 2-P               | 29% / 0.145, 27% / 0.137  | 43% / 0.219, 43% / 0.224   | 51% / 0.253, 52% / 0.257  | 48% / 0.231, 48% / 0.231  |
| Dallas                  | 99.7% / 0.984, 99.8% / 0.994 | 100% / 0.996, 99.8% / 0.996 | not run                | not run                   |

**The one clear loss is Roark weak at 200 iterations, and the root `c` causes it, not removing CVaR.** That budget wasn't in the tuning runs. Roark weak at 200, 2000 battles, same seeds:

| `c`, root `c`, no penalty | Win  | 95% CI    | Value |
| ------------------------- | ---- | --------- | ----- |
| 0.42, 0.42                | 9.2% | 8.0-10.5% | 0.019 |
| 0.3, 0.3                  | 8.7% | 7.5-10.0% | 0.019 |
| 0.3, 0.6                  | 5.8% | 4.8-6.9%  | 0.013 |
| 0.3, 1.2                  | 2.1% | 1.6-2.8%  | 0.005 |

Without the penalty and with no larger root `c`, the old 8% holds. A larger root `c` spreads 200 iterations thinly over the first moves, and by 1000 the difference is gone (44% vs 47%, not significant). The app isn't affected: its stop rule needs 5000 visits on one node, so it runs at least 5000 iterations unless stopped by hand or given a lower cap. It does matter for this plan: Step 2's baseline runs at 0.02 s, about 200 iterations. See Step 7.

**Speed.** Iterations/s rose 2% in Roark weak and Barry 2-P, 10% in Roark good and 18% in Dallas, all inside the usual 5-30% timing noise. Rollout times moved too with no rollout change, so this doesn't show a speedup from removing CVaR. Backprop did drop in all four fights (3.2 to 2.6 µs in Dallas), the step that lost its histogram update.

### Step 1b: `_select_expand`'s hot parts in njit (2026-11-15)

**Profile first** (scratch script with timers in a copy of `_select_expand`, 15 s per fight, the timers add about 1 µs per tree level). µs per iteration:

| Part                                     | Roark good | Roark weak | Barry 2-P | Dallas |
| ---------------------------------------- | ---------- | ---------- | --------- | ------ |
| select/expand                            | 104        | 73         | 81        | 35     |
| `NodeSnapshot.from_state`                | 27.3       | 30.2       | 30.9      | 0.6    |
| trainer AI pick (`return_idx`)           | 25.3       | 13.8       | 14.5      | 12.6   |
| `step_arr`                               | 21.3       | 9.4        | 11.6      | 8.8    |
| Python calls and glue, every tree level  | ~20        | ~12        | ~14       | ~10    |
| mean depth, new nodes per iteration      | 7.0, 1.13  | 3.5, 1.14  | 4.6, 1.22 | 4.1, 0.03 |

The snapshot cost about 25 µs per new node, all of it Python loops over 12 slots x 13 columns. The AI pick and `step_arr` (about 5.7 µs per level together) are engine work that neither design changes. The rest was about six separate Python-to-njit calls per level at 0.3-0.6 µs each.

**Chosen: the smaller design** (your OK, 2026-11-14). `Node` objects stay. The flat-array tree would remove maybe 1-2 µs more per level, against rewriting the serializer, `helper.py`, Continue, Auto-continue and `reconstruct_battle_array`.

- `_fill_snapshot` (njit) fills the snapshot's arrays. `from_state` allocates them with numpy first: arrays Numba allocates and returns cost about 590 B more per node (5,263 against 4,677 B measured on 200,000 snapshots), and filling arrays numpy made was also the fastest variant (1.48 µs against 1.88).
- `_select_step` (njit) is one selection level in one call: `best_slot`, the AI pick at `TURN_START`, `step_arr`, `node_key`, then the new state's terminal flag and `valid_action_mask`. `_expand_step` is the same after `random_untried_slot`. Both share `_advance`. `GameState.after_step` does `step`'s bookkeeping for them; `GameState.step` itself is unchanged.
- `TREE_C = 0.3` names `best_action`'s default so `_select_expand` can pass it. Same value.

**Same tree.** The RNG calls happen in the same order, so a seeded search builds exactly the same tree: 20,000 iterations per test fight, seed 37, prune every 2500. A hash over every node's key, visits, wins, deaths, expanded mask, foe moves, stats rows and snapshot arrays (bytes, dtype, shape) matched before and after on all four fights, death-phase nodes included.

**Speed** is in `docs/NN_MEASUREMENTS.md`: +11% to +29% iterations/s, select/expand down 16-36%. About 45-72 µs of select/expand is left, mostly the AI pick and `step_arr`.

`test_only_the_root_uses_root_c` spied on `Node.best_action`, which selection no longer calls. It spies on `_select_step` now and checks the same thing.

### Step 2: scenario sampler, arena, whole-game baseline (2026-11-15)

**Data added.** PkDB's `tms`: each species' TM and HM moves from the DEX tab (TM/HM codes in columns 13 and 20 of a block, the move next to them), in TM order after `tutor`. All 100 codes match `ItemLocationDB.json`'s moves, Mew's block says "every TMs and HMs" and gets all 100, 16 species learn none. Added by a one-off script, not kept. `NeuralNetwork/data/availability.json`: a location's first split is the first sheet split tab (ROARK SPLiT to CHAMPiON SPLiT) whose headers walk through it, 68 of 88 locations; 15 are judged, each with its reason under `judged`, and 19 are post-game. Encounter methods open by where `ItemLocationDB` places the rods and HM03. Razor Fang, the one evolution item `ItemLocationDB` lacks, is at its vanilla place ([pp] `hidden_items.h`, Route 214). `single_gender` comes from [pp]'s `gender_ratio`.

**Deviations.** The battle builder went to `Utils/build.py`, not `Utils/helper.py`, since the Engine imports `Utils/helper.py` (your OK). `benchmarks/fights.py` uses it too, which raised my side's friendship from 70 to 255 in the four test fights; none of their teams has Return or Frustration. The arena's CLI is a `benchmarks.run` section (`baseline`), so it shares the cache, keep-awake and report code. The "nearly decided" filter isn't in the sampler: the check below is there to set its thresholds.

**Sampler choices** (the plan left them open): starter line in 75% of teams, 15% of slots from all of PkDB as drawn, an evolution that works happens 90% of the time, per move slot 20% an older level-up move, 20% a TM the split has, 5% a tutor move, half the team holds an item (one of each). A static encounter or gift above the split's top level waits for a split that fits it. Bench set bosses are drawn by fight (a rival's three variants are one fight), Gym Leaders and the Champion weighted 3x.

**What the baseline showed** is in `docs/NN_MEASUREMENTS.md`. The surprise was cost: late fights run 31-44 µs per iteration like early ones, and take 6-15 searched decisions.

### Step 3: state encoder (2026-11-15)

**What it encodes.** Per move, static from `MOVE_TABLE[id]`: category, base power, accuracy, crit, OHKO, priority, multi-hit, switches, fixed damage, volatile/side condition, crash, selfdestruct, recoil, charge/recharge, drain, boosts, status, the 10 flags that change outcomes (`MIRROR` and `NO_SLEEP_TALK` only matter to Mirror Move and Sleep Talk), and the secondary effect. Dynamic: PP share of `max_pp`, no PP, blocked (`move_blocked`, `imprisoned` by the foe's active), last used, effective power (`variable_power`) and type (Weather Ball, Normalize, Hidden Power), and against the opposing active: effectiveness through `matchup_types`, damage as a share of its current HP (capped at 1) and a KO flag. Per Pokemon: HP, stats, level, stages, status and its counters, the timers and locks, gender, item flags, types, both volatile bitmaps bit by bit. Field: weather, effective weather, Trick Room, Gravity, phase, pending foe move, enter-field flags, who is faster (`check_speed` with Tailwind and Trick Room), both sides' bits and timers, Future Sight damage as a share of that side's active, the AI's bag items, `MY_LAST_MOVE`, `AI_TOOK_DMG_LAST_TURN`, `AI_KNOWS`.

**Matchup without RNG.** `calculate_damage` at a fixed roll of 92 (the middle of 85-100), no crit. Magnitude is the only damage path that draws (`magnitude_power`): the encoder runs it as Earthquake's id with power 71, its average, which keeps the doubling against Dig. Immunity follows `rollout_pref` (type, Levitate, Magnet Rise, `ability_immune`). Expected damage: a 2-5 move 3 hits (`MULTIHIT_PROB`'s mean, 5 with Skill Link), a fixed count that many, Triple Kick its three kicks (10, 20, 30), Present 0.4 x 40 + 0.3 x 80 + 0.1 x 120 power hits (`_present_move`'s odds, the heal as 0), Beat Up one `beat_up_base` hit per healthy party member. A resist berry halves the first hit only, like the engine (`resist_berry_applies`, the read-only half of `resist_berry`, split out for this; `beat_up_base` likewise from `beat_up_damage`). Fixed damage: level for Seismic Toss / Night Shade and Psywave (its average), half HP for Super Fang, Endeavor's difference, what a Bide under way would release (2 x `DMG_TAKEN`), 0 for Counter, Mirror Coat and Metal Burst.

**Deviations.** The writers fill caller buffers instead of returning a new array, so a leaf allocates nothing; `to_nn_input` stays as the allocating wrapper `benchmarks/` uses. Bitmap features come from the enum classes, so a new bit gets a feature by itself and only has to be listed in `coverage.py`. The JIT check that ran at import moved to `test_jit_smoke.py` (`encoder` case, plus a test that the compiled encode matches the Python one on 27 start states).

### Step 4: inference and weights file (2026-11-15)

**The network.** Move encoder: `[static, dynamic, move embedding]` -> 32, relu, mean over the moves a Pokemon has (not a fixed /4). Pokemon encoder: `[features, move pool, species, ability, item embeddings]` -> 64, relu. Head: my active, foe active, mean of my live bench, mean of the foe's live bench (zeros when none), field -> 128 -> 128 -> 7, softmax. Fainted and empty slots don't enter anywhere: the benchmark prototype divided the bench sum by a fixed 5, which counted their bias. A fainted active (death phase) is a zero vector. Embedding defaults: move 16, species 16, ability 8, item 8 (meta fields, Step 6 can change them).

**Folding.** `pack` computes in float64 and stores float32: the move table is `W_static . static(id) + W_emb . emb(row(id)) + b` for all 468 `MOVE_TABLE` ids, so a leaf only multiplies the 27 dynamic features per move. Species, ability and item tables are `W_emb . emb(row(id))`, the Pokemon bias folded into species'. The packed array is 144k floats (564 KB), more than the 81k parameters, because the tables hold one row per engine id; the file stores the unfolded parameters. `layout(dims)` gives the offsets, and `pack` asserts its length against it.

**Masking.** `dead` = my Pokemon with an id minus the live ones, like `evaluate_terminal`. `win with d dead` is zeroed when `d < dead` or `d > team - 1` and the rest renormalized. Loss is never masked.

**Weights file.** `.npz` with `param/<name>`, `vocab/<kind>` (string arrays) and `meta` (JSON: format, encoder version and hash, layout hash, engine hash over `DataBase`, `Engine`, `Models`, widths, classes, training config). Loaded with `allow_pickle=False`. Format, layout, encoder, vocabulary kinds or a parameter shape that doesn't match raise `WeightsMismatch`. An engine-hash change and engine names missing from the vocabulary (they use row 0) only warn.

**Deviations.** Folding at load instead of a per-search static cache, and `inference.reference` instead of a stored output fixture (both your OK). `dims` travels next to `w` as a second argument. The test states are the engine scenarios' and one sampled battle per split's start states plus every fourth state of five played battles, which include fainted Pokemon of mine for the mask test. The bench shuffle test permutes each side's non-active party blocks.

### Step 5: data generation (2026-11-15)

**Search mode.** `datagen.search_counts` is `arena.search` at a fixed iteration count, with the same prune and stop check every 2,500 iterations (it never fires at 1000). Next to the tree it counts, per root action slot, the outcome class (`outcome_class(win, dead)`: loss, or win with 0-5 dead) of every iteration whose first step took that action. The row keeps the chosen action's counts, so they sum to its visits, and the visits of every slot (they sum to the iterations). `SearchEngine/` is unchanged. The chosen action is the most visited one, as in the arena.

**Bring-up mode.** My side plays `rollout_arr(battle, 1)` one call per decision: exactly today's rollout policy (heuristic 48% of the time, else random), with no new njit code. Each state with a choice gets 16 rollouts on copies.

**Scenarios.** `data_scenario(seed, split)` picks the trainer like `_named_draws` (bosses by fight, Gym Leaders 3x, 40% of draws), then `draw_scenario`. A draw equal to any bench-set scenario (as sorted JSON) is dropped, and so is a nearly decided one (`arena.nearly_decided`, the same seed). Both drops are counted in the shard's meta.

**Deviations.** The command line is `NeuralNetwork/make_data.py`, not `datagen.py`: Numba's cache setting is read when the engine is imported, so the module run by `python -m` can't import the engine at its top (the same reason as `make_bench_set.py`). Shards are one task of 50 seeds each, written through a temporary file, so a run resumes by skipping shards that exist; the parent keeps two tasks per worker in flight and starts none after the time limit. Decisions with one valid action aren't stored in either mode (`KNOWN_GAPS.md`).

**Measured.** 10 minutes of each mode on 8 workers, Roark split (`docs/NN_MEASUREMENTS.md`). The search rate matches the old 2.5-3.5M per night estimate. 31% of draws are nearly decided in both runs.

### Step 7: search integration and Gate 2 (2026-11-16)

**Leaf.** `inference.leaf_value` is one njit call: `evaluate`, then win = 1 - P(loss), dead = Σ P(win with d dead) · d (so `dead / wins` in `_backprop` stays deaths per win), value = Σ P(win, d) · (1.0 or 0.67 - 0.1 · d) - P(win) · min(0.10, turn · 0.0005). The turn penalty at the leaf's turn is the least the battle can still get (your call). `inference.Net` holds `(w, dims)` and the buffers. `my_mcts` doesn't import `NeuralNetwork`: it calls `net.leaf_value`.

**Arena.** `Agent.weights`, each worker loads a Net once (`arena._NETS`) and `warm` plays one battle per weights file so no timed decision compiles. Tests: fractional backprop, terminal leaves never ask the network, rows add up with a network, `net=None` builds the same seeded tree as `_rollout` written out, `leaf_value` against the probabilities (Python and compiled), a network battle in the arena.

**Gate 2 on the bench set** (`benchmarks/results/2026-11-16_1304.md`): passed at 0.02 s only. Bucketed by the baseline's 32-rollout estimate, the gain sits in contested fights; the 117 hopeless and 79 easy scenarios barely move. So (your call) the contested set was defined before running it: win share above 0 and at most 0.5, 300 Roark scenarios from seed `CONTESTED_SEED`, none in the bench set, 1,327 draws. On it Gate 2 passed at 0.1 and 0.5 s (`2026-11-16_1355.md`). Accepted as Stage A's pass (your call): Roark is the easiest split and the close fights showed the gain.

**Deviations.** Gate 2 moved from the bench set to the contested set. The speed multiple was measured on the bench set only, where the rollout curve is flat from 0.1 to 0.5 s, so its numbers there (2.9-10x) aren't reliable. 0.02 s wasn't run on the contested set.

### Step 8: improvement loop and Gate 3 (2026-11-21 to 2026-11-23)

Moved from `NN_PLAN.md` on 2026-11-23, the text unchanged.

`NeuralNetwork/loop.py`, unattended overnight, holding the PC awake like Step 5: generate with the current best search, train, run the arena against the previous best, keep the new model only if it wins. The arena runs alone because its budgets are wall clock. It runs on all splits. **Gate 3**: stop when two generations in a row fail to improve.

**Plan (your OK, 2026-11-21; the open points at the end are still yours).** Measurements in `docs/NN_MEASUREMENTS.md`: "Why network battles take more decisions" and "How much data".

- **Why now.** In 11% of contested battles `who_all`'s search stalls: 10+ decisions that don't hurt the foe (Protect, Rest, Substitute, switching back and forth). There its estimate is 88% while those battles win 54%. The search finds positions the network overrates, and the training data, played by the rollout search, rarely has them. More of the same data doesn't fix it: the models on 25%, 50% and 100% of `search_all_1000` play 15.9, 16.0 and 15.7 turns per contested battle. The loop trains on the positions the network's own search reaches, labelled by how they really ended. (your call, 2026-11-21) Step 8 comes before Step 10, and the first generation searches 1000 iterations per decision.
- **8a. Data from the network's search.**
  - `datagen.search_counts` takes a net: leaves go through `_evaluate_leaf(path_state, net)` like `arena.search`, and `play_search` passes it on.
  - `make_data search --model <name>` loads `.nn_data/models/<name>/value.npz`. The run folder carries the model's name and `run.json` its weights hash, so a run can't resume with other weights.
  - Shard format 3 adds `q`: per root action slot, the mean backed-up value (`root.stats[:, 1] / root.stats[:, 0]`, 0 where unvisited), in rollout runs too. With `visits`, it's what Step 10 picks its target from, since format 2 keeps outcome counts for the chosen action only. Readers take formats 2 and 3.
  - A network leaf has no outcome class or dead set, so `counts` and `dead_counts` stay 0 in those runs. lam 1.0 doesn't read them, and `make_model train` refuses a lam below 1 on such shards.
  - Tests: a network run's shard round-trips, `q` matches the root's stats, and a run refuses to resume with other weights.
  - A 10-minute run measures states per hour before the first night. The estimate is about 400k (the network's iterations cost about 18% more than rollouts' at 0.1 s), so about 3M states a night.
  - **Done (2026-11-21).** `make_data search --model`, `--first-seed`, shard format 3 with `q`, `make_model`'s lam check, and 6 tests in `tests/test_nn_datagen.py`. Measured: 572k states/h on all splits, more than rollout search's 476k, since a network leaf costs less than a rollout. Battles per hour are about level (43k against 46k), and network battles keep more rows (13.5 against 10.4). So about 4M states a night (`docs/NN_MEASUREMENTS.md`).
- **8b. Training.** From scratch every generation, with `make_model train`'s defaults: 22 minutes for 9M rows today, about 50 at 20M. Held-out scenarios stay held out, since the split hashes the seed. If the stall estimates don't move, the fallback is weighting the newest generation's rows up.
  - **(your call, 2026-11-21) A window, not every folder so far.** A row's label is how the battle went for the player who played it, so old rows pull a position's value toward an older, weaker player's result. That's harmless where it shifts every action alike, but it hurts where new strategies live: positions that are only good when played well (a set-up sweep, a switch that saves a Pokemon, a stall that works), which the rollout search played badly. Rated low, the search tries them less and gets no data to correct them. `who_all` is already about 5 points pessimistic on positions a stronger rollout search played (75% against 81%).
  - Generations 1 and 2 train on everything: `search_all_1000` plus each generation's folder. One night alone (about 3M rows) is near the 25% model's size, which played clearly worse (0.585 against 0.618).
  - From generation 3, when the loop's own data is about the size of `search_all_1000`, a second candidate trains without `search_all_1000` and the arena picks between the two (about an hour more that night).
  - After that, a window of the newest generations, about 10M states. The stall check runs every generation, so stalls coming back once their positions leave the window show up.
- **8c. Checks per generation,** all at fixed iteration counts, so the results don't depend on load and the loop can run with the PC in use:
  - Gate 1 on `search_all_1000`'s held-out set, per split, so nothing regresses.
  - Calibration on the newest generation's held-out rows, positions the current best's search played: estimated against real win, by decile and by the run of decisions without hurting the foe. `who_all` today: 80% against 76% at 0, 88% against 54% at 10+.
  - The stall table on gate2app's 900 scenarios at 2,500 iterations: decisions per battle and the share of battles with 10+ decisions that don't hurt the foe (network 11%, rollouts 3%). The scratch script becomes a `benchmarks.run` section.
  - The arena: the candidate against the current best and against `who_all`, on the whole contested set (2,700), paired, at 2,500 iterations per decision. Same widths means the same leaf cost, so an iteration count is equal time. Wall clock only when widths differ, and then the arena runs alone. About 30 minutes per arm.
  - **Done (2026-11-21).** `arena.Agent(iterations=...)`; every arena battle records `longest_quiet` and `summarize` its `stalled` share (10+ quiet decisions, `arena.QUIET_RUN`); `gate.onpolicy_calibration` (deciles, quiet runs, the calibration error in points). The stall table comes from the arena's own battles, all 2,700 contested scenarios per model, not a second run on gate2app's 900, so no separate `benchmarks.run` section. Gate 1 is reported, not gated. The arena caches each model's battles, since fixed iterations repeat exactly, so a generation plays only its new candidates (about 12 minutes each on 8 workers).
  - First number (2026-11-21): `who_all` on its own play (the 98k states of `measure_search_1000_who_all`) is off by 9.7 points, overconfident in every middle decile (54% estimated against 31% won, 79% against 55%). On rollout-search positions it's within 4. Generation 1's candidate is measured against that.
- **8d. Keep rule and Gate 3.**
  - A night of data (about 4M states, measured in 8a) adds about half a doubling to the first generation's 10M, and a doubling is worth about +0.016 in play, so volume alone moves the arena about +0.008, under its ±0.017. A significance test per generation would reject real gains.
  - Keep the candidate when its paired value against the current best is above 0 and its stall share and on-policy calibration aren't worse. Every generation's data goes into the window, also a rejected candidate's (the current best played it).
  - **Gate 3:** stop when the best model isn't significantly ahead (95% CI) of the best of two generations before, checked from generation 2 on. It replaces "two generations in a row fail to improve", which can't be measured at this effect size.
  - **Done (2026-11-21)** in `loop.keep_rule` and `loop.gate3`. "Not worse" is: the stall share not significantly higher (95% CI of the paired difference), and the calibration error at most `CAL_SLACK` (1 point) above the current best's. A Gate 3 against an unchanged best (nothing kept in two generations) stops without a test.
- **8e. `NeuralNetwork/loop.py`.** Generation k: data with the current best (`--hours`, default 7), train, checks, keep or not, then a report in `.nn_data/loop/gen<k>/` and a line in `docs/NN_MEASUREMENTS.md`. It holds the PC awake and resumes at the stage it stopped. One generation per night.
  - **Done (2026-11-21).** `python -m NeuralNetwork.loop [--generations N] [--hours 7] [--workers 8] [--status]`, state in `.nn_data/loop/state.json`, tests in `tests/test_nn_loop.py`. Generation k's data is `.nn_data/loop_gen<k>` from seed 1,100,000,000 + k × 10,000,000, candidates `.nn_data/models/loop_gen<k>` (and `_nobase`). The data stage runs make_data for what's left of `--hours` (the shards' seconds over the workers), and refuses while a shard is less than 10 minutes old.
  - Generation 1's data started by hand on 2026-11-21 at 14:31 (`make_data search --split all --model who_all --first-seed 1110000000 --hours 8 --workers 7 --name loop_gen1`, 7 workers so the 8th stayed free for building 8c-8e), about 4M states by 22:40. The loop then takes it as its data stage and goes on from training.
- **8f. The first two generations, a bigger arena, newer data first (2026-11-22).**
  - The first run (`--generations 2`, 2026-11-21 to 22): `loop_gen1` kept (+0.016 ± 0.018 against `who_all`), `loop_gen2` not (-0.014 ± 0.017 against `loop_gen1`), and Gate 3 stopped the loop (`loop_gen1` against `who_all`, not significant). On its own play `loop_gen1`'s calibration error is 4.7 points against `who_all`'s 9.7-11.8, and stalls fell from 9.7% to 8.2% and 7.4%. Gate 1 on the base fell from 10 of 10 splits to 7 and 3.
  - Both decisions were inside the arena's noise: a generation adds about 0.3-0.5 of a doubling (about +0.005 to +0.008 expected), the arena resolves ±0.018.
  - **(your call, 2026-11-22) A bigger arena: 1,500 contested scenarios per split, 13,500.** `make_bench_set --contested-extra` writes `NeuralNetwork/data/contested_extra.json`, 1,200 more per split with the same filter, none in the bench set or the contested set (5 minutes on one core). The loop's arena is the contested set then the extra (`loop.arena_scenarios`), seeds by place, so the 2,700 battles already played stay. The cache is per scenario. About ±0.008, and about 57 minutes per new model on 8 workers. Gate 2's benchmarks keep the 2,700.
  - `python -m NeuralNetwork.loop --redecide` decides generations 1 and 2 again on the 13,500, keeping the first decisions in `state.json` (`first_decision`) and `report_first.md`. `--compare A B` plays A against B on the arena set.
  - **(your call, 2026-11-22) Newer data first, tested before the loop uses it.** Rows weighted by who played them: the current best's data 1, the best before it 1/2, then 1/4 and so on, the base (rollout search) the oldest. Nothing is dropped, and an epoch keeps the flat window's rows, so the steps don't change: each shard is drawn about its expected passes (`make_model train --weights`, `train.epoch_order`). For base, generation 1 and generation 2 that's 0.54, 1.08 and 2.17 passes per epoch. The best epoch is still picked on every folder's held-out rows: validation fell every epoch for `loop_gen2`, so it's the last epoch either way.
  - The test: `loop_gen2_recent` (weights 0.25, 0.5, 1) against `loop_gen2` (same data, flat) on the 13,500. If it wins, the loop's candidates train weighted (the no-base candidate too); if not, the window stays flat. The other way to make the newest generation count more, two nights per generation, only if weighting loses.
  - The result (2026-11-22). Decided again on the 13,500: `loop_gen1` kept (+0.014 ± 0.008 against `who_all`, stalls 7.8% against 10.2%), `loop_gen2` not (-0.000 ± 0.008 against `loop_gen1`, stalls 7.8% both), and Gate 3 goes on (+0.014 ± 0.008), so the loop isn't stopped. Weighting lost: `loop_gen2_recent` minus `loop_gen2` is -0.008 ± 0.008 in value and +1.4 ± 0.5 points in stalls (9.2% against 7.8%), with the same calibration on generation 2's play (2.33 points against 2.31). The window stays flat.
- **8g. Generation 3, the loop's end, a wider network (2026-11-23).**
  - Generation 3 (played by `loop_gen1`, 3.9M states): `loop_gen3` and `loop_gen3_nobase` tied (nobase minus with -0.001 ± 0.008), so the base stays in. `loop_gen3` kept against `loop_gen1` (+0.005 ± 0.008, stalls 7.7% against 7.8%, calibration 1.4 points against 4.2 on generation 3's play), then Gate 3 stopped the loop (+0.005 ± 0.008 against `loop_gen1`). Best: `loop_gen3`.
  - The gain came in generation 1. After it the estimates got more honest (at 10+ quiet decisions `loop_gen1` estimates 62% and wins 54%, `loop_gen3` 55% and 54%), the play only about what a night's data predicts (8d), inside the arena's ±0.008.
  - **The test:** `loop_gen3_w48`, 48/96/192 (who head 32, as now), on `loop_gen3`'s data with its settings and seed, against `loop_gen3` at equal time. The window holds 21.6M states, past Open's 20M below.
    1. Offline: each run's best epoch by ce + who on the same held-out rows. Stop unless the wide one is lower by more than 0.003 (the seed spread). Its calibration on generation 3's held-out rows.
    2. Speed: both on the first 100 contested scenarios per split at 2,500 iterations, on one pool with their battles interleaved. Microseconds per iteration give the wide model's count for equal time.
    3. Arena: `loop --compare loop_gen3_w48@N loop_gen3` on the 13,500, `loop_gen3`'s battles cached. Kept by the loop's keep rule.
  - **(your call, 2026-11-23) Equal time by iteration count, not wall clock** (8c): the same battles whatever the load, `loop_gen3`'s cached battles reused, and the PC free except during the speed step. `loop --compare` takes `MODEL@N`, cached in `.nn_data/loop/arena/MODEL@N.json`.
  - If it's kept, moving the loop and the app to it is a plan of its own (the loop trains at the default widths, and Gate 3 would compare across widths). If not, 32/64/128 stays.
  - The result (2026-11-23): stopped at step 1. Both best at epoch 6: ce + who 0.7086 against 0.7089 (-0.0003, a tenth of the seed spread), ce 0.5559 against 0.5569, who 0.1527 against 0.1520, Brier 0.0806 against 0.0812. Calibration on generation 3's held-out rows 1.63 points against 1.38. The wide one didn't overfit (validation fell every epoch), it just learned no more: at 21.6M states 32/64/128 still isn't short of capacity. No speed step, no arena, and 32/64/128 stays. Weights in `.nn_data/models/loop_gen3_w48`, numbers in `.nn_data/wide_test/check.json`.
- **Open (your call):**
  - One night per generation (recommended), or longer ones. **(your call, 2026-11-21) One night.**
  - The keep rule and Gate 3 above. **(your call, 2026-11-21) As above.**
  - Fixed iteration counts for model-against-model arenas. **(your call, 2026-11-21) Yes, 2,500.**
  - A wider network once the data passes about 20M states: 32/64/128's train loss stopped falling at 7M (0.430 at 50%, 0.435 at 100%), and 48/96/192 overfit then. Tested in 8g: no gain at 21.6M either.
  - Gate 2 at the app's length (10 s, 6.6 hours) only at the end, before shipping.

### Step 9: ship (2026-11-23)

The plan and what was built, as they stood in `NN_PLAN.md`.

- `BattleConfig` option, on by default only if you say so after Gate 2. Clear fallback to rollouts when weights are missing or mismatched. `_warm_up` compiles the network path.
- Backend and `frontend/src/types.ts` report which evaluator ran, with a small indicator in the top bar. Win probability stays the primary metric.
- Installer builds with the weights, without torch or `.nn_data/`.
- Update CLAUDE.md (Layout, Commands, how to retrain), the notes files and the README paragraph.

**Built (2026-11-23).** **(your call) The network is the app's evaluator, with no switch and nothing on screen saying which one runs:** rollouts were the placeholder. `backend/main.py` loads `NeuralNetwork/data/loop_gen3.npz` (`APP_MODEL`) once, in the warm-up or the first search, gives each search its own `Net`, and falls back to rollouts with the reason in the backend log. The warm-up compiles both paths, since the worth computation still searches with rollouts. Each search's record names its network and `backend.replay_search` replays with it. The installer leaves `NeuralNetwork/data`'s test sets out (26 MB, your call) and its smoke test loads the bundled network. The outcome card says "of visits" instead of "of rollouts". A start from the Numba cache takes 1.3 s. A cold start on a quiet PC takes 195 s, 183 s of it without the network.

**Gate 2 at the app's length on `loop_gen3` (2026-11-23), `docs/NN_MEASUREMENTS.md`: passed**, +0.052 ± 0.031 over rollouts at 10 s on the 900 contested scenarios. All of it is fewer deaths (0.90 to 0.58 per win, clean wins 35% to 46%); wins are -2.1 ± 3.2 points. Not ahead of `who_all` at this length (-0.007 ± 0.037, unpaired): 900 battles can't see the loop's +0.02.

**The installer.** Its smoke test failed at first: the bundled Python had no `psutil`, which `NeuralNetwork/arena.py` imports and `SearchEngine/worth.py` has reached since `2486a03` (2026-11-16; `sets.py` imports it too), so no installer could be built since then. `psutil` is in `RUNTIME` now (your call). The whole `npm run dist` sequence then ran with another output folder: 206.6 MB, no torch, `.nn_data/` or test sets, and the packaged backend loads the network, warms up cold in 191 s and records a search with `loop_gen3`. The top bar's tooltip says "about 3 minutes" instead of "a minute or two" (your call).

## Discoveries (noticed, not changed)

Places where the sheet disagrees with itself or with PkDB, and PkDB was deliberately left alone. They matter if a later step reads those tabs.

- **Nidorina's DEX block has Charmander's stats** on all three lines (39/52/43/60/50/65). PkDB and the STATS tab agree on 70/62/67/55/55/56, so PkDB is unchanged.
- **The STATS tab has Giratina's two forms swapped.** The DEX COM lines agree with PkDB (Altered 150/100/120/100/120/90, Origin 150/120/100/120/100/90), so PkDB is unchanged.
- **LEARNSETS tab errors:** `Twinneedle` on Beedrill and Cloyster, and `Thrash` at level 50 on Wailord. DEX has `Twineedle` and `Amnesia`, and Amnesia is the one that fits: the rest of Wailord's list mirrors Wailmer's, which has Amnesia in both tabs.
- **Snover and Abomasnow:** the sheet writes Ice/Grass on all three lines, PkDB Grass/Ice. Order only, and the engine sites checked read both types together, so PkDB is unchanged.
- **`Anticipate`** is the sheet's name for PkDB's `Anticipation` (7 species). Spelling only.
- **Full battles prune sooner than the app.** `mcts_loop` prunes every 500 iterations (`SearchEngine/my_mcts.py:278`), the backend every 2500 (`backend/main.py:260`). Low `c` sets reach `prune_dominated`'s 88% sooner, so they could score a bit differently in these tables than in the app. Not measured. Every win-rate table here uses 500, so they stay comparable.
- **Two fights never reach the stop rule.** At the first turn of Roark weak and Barry 2-P, no search stopped within 350,000 iterations, under the old values or the new ones. That took 29-42 s on a busy worker. The app keeps going to its cap, 500,000 by default in the UI, so it waits longer (not measured). Roark weak's top action still has only 12% of the visits there.
- **`quality` and the tuning stages share seeds.** Both use `100_000 * iters + i`, so re-running `quality` replays battles that helped choose the values. `tuning`'s fresh-seed stage starts 50,000 seeds later for that reason.
- **`ROOT_C` costs wins at very low budgets.** Roark weak at 200 iterations wins 2.1% with 1.2 and 8.7% with 0.3. The app runs at least 5000 unless stopped by hand or given a lower cap, so only Step 2's 0.02 s arm and anything else near 200 iterations feels it.
- **Every Pokemon costs the same.** `evaluate_terminal` only counts deaths, so losing the team's best Pokemon scores like losing its worst. It didn't cause the picks in Step 1a, but it does shape which Pokemon the search is willing to lose.
