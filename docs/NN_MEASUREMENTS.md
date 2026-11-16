# Neural network: measurements

Moved out of `NN_PLAN.md` on 2026-11-14 to keep it short. Read this when a step needs a number.

**These tables are the early-game baseline.** Four fights at level 12-18, measured 2026-11-05 and 2026-11-06, before the engine ran the whole game. Their win rates and deaths still describe those four fights under Step 1a's values. Their timings are older than the engine's growth (next section), and nothing here covers a fight past Roark. Step 2 in `NN_PLAN.md` measures the whole-game baseline that replaces them.

In the text below, "Design decisions" is the list in `NN_PLAN.md` and "Step 1a" is in `docs/NN_LOG.md`.

## Since these tables (2026-11-13)

From `benchmarks/results/2026-11-13_1011.md` (`quick`, 20 s per fight, one run), against the "Where the time goes" table below (30 s, mean of 2 runs). Timings move 5-30% between runs, but the six reports from 2026-11-08 to 2026-11-13 all sit below the old numbers (Roark weak: 7,220 to 6,037 iterations/s).

| Fight       | Iter/s           | select/expand | rollout         |
| ----------- | ---------------- | ------------- | --------------- |
| Roark, good | 11,030 → 7,270   | 62 → 89 µs    | 22 → 40 µs      |
| Roark, weak | 8,410 → 6,134    | 52 → 62 µs    | 62 → 95 µs      |
| Barry 2-P   | 11,980 → 9,654   | 60 → 66 µs    | 18 → 31 µs      |
| Dallas      | 36,880 → 26,945  | 22 → 31 µs    | 1.6 → 2.5 µs    |

- The cause wasn't profiled. The engine went from 221 to 467 moves in that time.
- The network kernels didn't move: the 64k candidate takes 10.5 µs for a full forward and 6.1 µs with the move part cached, and a sliced 128x128 layer 0.66 µs.
- So a leaf at about 20 µs now costs less than a rollout in three of the four fights, by more than before.
- The state is 4788 `int32` in today's working tree (12 x 395 + 48), 18.7 KB raw. That report measured 4667, before the exp slots, and the tables below say 4282.
- That report's "Converged?" column still times the old stop rule of 5,000 visits. The app's is 30,000 (`KNOWN_GAPS.md`).

## Step 1b, select/expand in njit (2026-11-15)

`python -m benchmarks.run search`, 20 s per fight. Before: one run, `benchmarks/results/2026-11-14_2347.md`. After: mean of two runs, `2026-11-15_0013.md` and `2026-11-15_0017.md` (8,284 and 7,509 iterations/s in Roark good show the spread). Background load 5-10% throughout.

| Fight       | Iter/s           | select/expand  | rollout        |
| ----------- | ---------------- | -------------- | -------------- |
| Roark, good | 6,631 → 7,897 (+19%)   | 97.8 → 72.2 µs | 43.5 → 44.2 µs |
| Roark, weak | 5,688 → 6,288 (+11%)   | 69.2 → 44.8 µs | 99.4 → 106.3 µs |
| Barry 2-P   | 8,968 → 11,534 (+29%)  | 71.6 → 45.9 µs | 33.1 → 32.8 µs |
| Dallas      | 25,520 → 29,004 (+14%) | 32.6 → 27.5 µs | 2.7 → 2.9 µs   |

- Roark weak gains least because its rollouts are 70% of an iteration.
- Tree KB/it isn't comparable between runs: the same code gave 1.94 and 6.04 in Roark weak. The snapshot's memory was measured directly instead (`docs/NN_LOG.md`, Step 1b) and is unchanged.
- The profile behind the change is in `docs/NN_LOG.md`, Step 1b.

## What the measurements say (2026-11-05)

Every number here is from the home PC, which does the training and will run the finished network. The i5-8400's numbers are in git (commit 294a567).

To measure again, run `python -m benchmarks.run quick` (search speed and network kernels, about 1.5 minutes) or `all` (about 8 minutes). Each run records the machine and compares itself with earlier runs of the same length in `benchmarks/results/`. Timings move 5-30% between runs with no code change, most when other programs are busy. The tables below are the long version, `all compile quality25k --long` (about 1.5 hours): timings from `benchmarks/results/2026-11-05_2112.md`, win rates from an earlier run with the same seeds, which that command repeats exactly. The "Where the time goes" and full-battle tables were measured again with Step 1a's values, in `benchmarks/results/2026-11-06_1923.md`. Step 1a has the old numbers next to them.

Machine: Ryzen 7 7800X3D (8 cores, 16 threads, 96 MB L3, AVX-512), 32 GB DDR5-6000 (about 16 GB free with the desktop open), RTX 5070 Ti 16 GB (driver 610.88, CUDA 13.3, about 14 GB free), 2 TB SSD with 980 GB free. Python 3.15.2, numba 0.68.1, llvmlite 0.50.0 (LLVM 22, targets `znver4`), numpy 2.5.4. The desktop stayed open during the timings, at about 10% of the machine. On its Balanced power plan **this PC sleeps after 45 idle minutes** and hibernates after 60.

Test fights, defined in `benchmarks/fights.py`. TrainerDB entries are used whole with only the level changed, and foes keep their TrainerDB items:

- **Roark, good team**: Grotle 18 (Overgrow, Hardy, 31 IVs, no item; Razor Leaf, Curse, Tackle), Prinplup 18 (Torrent, Gentle, 30 IVs, Oran Berry; Water Pulse, Peck, Pound), then Psyduck 17 and Makuhita 17 from the weak team's entries.
- **Roark, weak team**: at 16, in this order: Diglett (Camper Curtis 1), Piplup (Barry 2-C), Geodude (Worker Colin 1), Makuhita (Youngster Sebastian 1), Psyduck (Lass Madeline 1), Torchic (Reporter Helen 1).
- **Barry 2-P**: the first 3 of the weak team at 14.
- **Dallas**: the first 2 of the weak team at 12, against Youngster Dallas 1.

The first version of this file only named the species, and its scripts stayed on the other machine. Win rates don't depend on the machine, so these definitions were recovered by matching its rollout numbers. Roark weak and Dallas reproduce them within noise. Grotle's and Prinplup's moves were the closest fit of the candidates tried, so that team may not be the exact old one. **Barry 2-P now has its Potion.** The old numbers only match without it (8.7% / 16.6% against the old 9% / 17%, and 5.7% / 12.4% with it), so the old row wasn't the real fight.

**Where the time goes.** Backend loop and stop rule, 30 s limit, one process, mean of 2 runs:

| Fight           | Iter/s | select/expand | rollout | backprop | Converged?                         |
| --------------- | ------ | ------------- | ------- | -------- | ---------------------------------- |
| Roark, good     | 11,030 | 62 µs (68%)   | 22 µs   | 6 µs     | Yes, 12.5 s                        |
| Roark, weak     | 8,410  | 52 µs (43%)   | 62 µs   | 4 µs     | No (best action 11% of visits)     |
| Barry 2-P       | 11,980 | 60 µs (72%)   | 18 µs   | 6 µs     | No (best action 47% of visits)     |
| Dallas          | 36,880 | 22 µs (82%)   | 1.6 µs  | 2.6 µs   | Yes, 0.7 s                         |

Against the i5, this CPU sped up tree work far more than rollouts (Roark weak: select/expand 6x, rollout 1.8x, probably the 96 MB cache). In the longest fight rollouts are now the larger part, and select/expand still leads everywhere else. Per-decision searches keep small trees and run faster, 13-35k iterations/s on one process.

**Rollouts are where the quality goes.** Win rate / mean `evaluate_terminal` value from the start of the fight, 20,000 samples per cell:

| Fight       | Rollout `heuristic_prob=0.48` (today) | Rollout `heuristic_prob=1.0` |
| ----------- | ------------------------------------- | ---------------------------- |
| Roark, good | 24% / 0.123                           | 60% / 0.429                  |
| Roark, weak | 0.9% / 0.003                          | 27% / 0.107                  |
| Barry 2-P   | 5.7% / 0.030                          | 12% / 0.073                  |
| Dallas      | 85% / 0.570                           | 99% / 0.595                  |

The same, for full battles played by search with today's rollouts: a fresh tree per decision, the most visited action, battle counts in brackets. Time per decision is on 8 pinned workers.

| Iterations per decision | 200                  | 1000                | 5000              | 25,000            |
| ----------------------- | -------------------- | ------------------- | ----------------- | ----------------- |
| Time per decision       | 10-18 ms             | 39-89 ms            | 0.34-0.45 s       | 1.7-2.3 s         |
| Roark, good             | 93% / 0.549 (2000)   | 98% / 0.736 (1000)  | 99% / 0.884 (300) | 98% / 0.920 (80)  |
| Roark, weak             | 2% / 0.005 (2000)    | 44% / 0.107 (1000)  | 80% / 0.254 (300) | 94% / 0.435 (120) |
| Barry 2-P               | 27% / 0.137 (2000)   | 43% / 0.224 (1000)  | 52% / 0.257 (300) | 48% / 0.231 (120) |
| Dallas                  | 99.8% / 0.994 (2000) | 99.8% / 0.996 (1000) | not run          | not run           |

What that shows:

- Today's rollouts read far below what the search actually achieves, because 52% of their moves are random. On Roark with a good team they say 24%, while 1000-iteration play wins 98%.
- When nearly every rollout loses, leaf values are all about 0 and the search can't separate actions. That's the 11% figure above, and the weak-team fight is where a plain heuristic (27%) beats 200-iteration search (2%). Search passes it by 1000 iterations.
- `heuristic_prob=1.0` costs the same and wins more, but it ignores deaths: on Dallas it wins 99% with 0.92 deaths per win, while search wins 99.8% with 0.00. It stays unused (see Design decisions); the column is kept as a measurement.
- A bigger budget keeps buying a lot in the Roark fights, so there is real room for a better leaf value to gain at low budgets. Barry flattens from 5000 iterations (52% and 48%, with overlapping confidence intervals), so that fight may simply be about even with this team.
- On this PC today's search already wins 94-98% of both Roark fights at about 2 s per decision. What's left at that budget is deaths: 2.3 per win with the weak team, 0.17 with the good one. So the network has to earn its place at short budgets or in fewer deaths.

**A network in njit is affordable:**

| Piece                                                        | Measured                 |
| ------------------------------------------------------------ | ------------------------ |
| Dense layer 128x128, plain `@njit`                           | 6.9 µs                   |
| Same with `fastmath=True`                                    | 0.7 µs                   |
| Same at unknown offsets (see Design decisions)               | 12 µs                    |
| Candidate network (64k parameters), full forward             | 12 µs                    |
| Same, static move part cached per search                     | 7.5 µs                   |
| Flat MLP on the shell's 2315 inputs (660k parameters)        | 27 µs                    |
| Shell `to_nn_input`                                          | 1.9-2.5 µs               |
| 20 damage calcs                                              | 1.5 µs (76 ns each)      |
| Numba call overhead, 1 array / tuple of 12                   | 0.1 / 0.7 µs             |
| Engine compile without cache                                 | 87 s, 1,130 MB RSS       |
| Engine start from the Numba cache (43 MB)                    | 0.8 s, 158 MB RSS        |
| Search tree memory, Roark weak team                          | about 5.2 KB/iteration   |
| Data rate at 200 it/decision, one process alone              | 69-130 decisions/s       |
| Data rate at 1000 it/decision, one process alone             | 13-35 decisions/s        |
| Data rate at 5000 it/decision, one process alone             | 2.5-9 decisions/s        |
| Data rate at 200 it/decision, 8 pinned workers               | 449-824 decisions/s      |
| Data rate at 1000 it/decision, 8 pinned workers              | 87-227 decisions/s       |
| Data rate at 5000 it/decision, 8 pinned workers              | 16-61 decisions/s        |

So a leaf (forward 7-12 µs, encoder budget 10 µs, about 20 µs together) costs less than a rollout in the Roark fights (62 and 22 µs), about the same in Barry (18 µs) and more in Dallas (1.6 µs), which converges in under a second anyway. In Roark weak an iteration would drop from about 118 to about 76 µs before any gain in quality. Select/expand then becomes 68% of it, which is why Step 1b stays first.

**The network's size isn't forced by the hardware any more.** Same structure with wider layers, on this CPU:

| Move / Pokemon / hidden widths | Parameters | Full forward | Move part cached |
| ------------------------------ | ---------- | ------------ | ---------------- |
| 32 / 64 / 128 (candidate)      | 64k        | 12 µs        | 7.5 µs           |
| 48 / 96 / 192                  | 134k       | 21 µs        | 14 µs            |
| 64 / 128 / 256                 | 230k       | 30 µs        | 20 µs            |
| 96 / 192 / 384                 | 499k       | 48 µs        | 36 µs            |
| 128 / 256 / 512                | 870k       | 76 µs        | 58 µs            |

**8 pinned workers is the setting.** Decisions/s at 1000 it/decision, 30 s each. Pinned means one worker per physical core, on logical CPUs 0, 2, ..., 14:

| Workers     | Roark, weak | Barry 2-P | Speed of each, against alone |
| ----------- | ----------- | --------- | ---------------------------- |
| 1           | 12.7        | 18.1      | 100%                         |
| 4, pinned   | 49.9        | 64.6      | 98% / 90%                    |
| 8, pinned   | 85.6        | 120.5     | 84% / 83%                    |
| 8, unpinned | 74.9        | 102.0     | 73% / 71%                    |
| 16          | 95.5        | 128.0     | 47% / 44%                    |

Hyper-threading adds 4-12% across three runs, so 16 workers gain little and leave nothing for the desktop. 8 unpinned workers lost 12-33% against pinned ones, and that varied a lot between runs (59-75 decisions/s in Roark weak). Cause not investigated; the Balanced plan's core parking is the first suspect. RAM isn't the limit any more: a worker peaks at 182 MB at 1000 it/decision and about 210 MB at 5000.

**The GPU wins training and loses inference.** Candidate network, torch 2.15.0+cu132 (a Python 3.15 wheel exists; 2.1 GB, 3.2 GB installed, against 129 MB for +cpu):

| Training setup                                                 | States/s    |
| -------------------------------------------------------------- | ----------- |
| GPU, data held in VRAM, batch 4096 or more                     | 2.2M        |
| GPU, batches copied from RAM, no encoding                      | 550-600k    |
| GPU, one process encoding on the fly at 2.5 / 5 µs per state   | 300k / 160k |
| CPU on 8 threads, no encoding (16 threads 95k, 1 thread 48k)   | 103k        |
| CPU on 8 threads, the same two encoders on the fly             | 84k / 63k   |

Those are at batch 4096 or more. One state through torch takes 109 µs on the CPU and about 400 µs through the GPU, against 7-12 µs in njit, so inference stays njit. Encoding is what limits a GPU trainer: at 5 µs per encode the training step is only about 20% of its time. With 7 pinned data workers running and torch held to core 0, batch 16384 still does 2.4M states/s in VRAM, batch 4096 and copies from RAM drop by half, and the workers lose 7-9%.

Data on disk: a state is 4282 `int32`, 16.7 KB raw. `np.savez_compressed` gives 224 bytes per state in battle order and 460 shuffled, on the test fights only, so sampled teams will compress somewhat less. Shards write at 18-25k states/s and read at 125-170k. 100k raw states take 1.6 GB of RAM.

**The shell's drift.** It reads 23 of 54 Pokemon slots, 19 of 72 move slots, 0 of 12 item slots, 15 of 34 field slots and 9 of 31 `VolStatus` bits. It has no `VolStatus2`, side conditions, Gravity, locks or timers, and no Baton Pass phase. It still imports and compiles.

## Step 3, encoder cost (2026-11-15)

One `encode` into preallocated buffers, called in an njit loop, best of 5 passes. 7800X3D.

| States                                   | First version | With the expected-damage matchup |
| ---------------------------------------- | ------------- | -------------------------------- |
| 2,000 states from the four test fights   | 6.11          | 6.92                             |
| Roark start states (30 scenarios)        | 4.94          | 5.63                             |
| Gardenia                                 | 5.82          | 6.83                             |
| Fantina                                  | 5.70          | 6.56                             |
| Maylene                                  | 5.53          | 6.20                             |
| Wake                                     | 6.10          | 7.12                             |
| Byron                                    | 5.97          | 6.67                             |
| Candice                                  | 6.21          | 6.35                             |
| Volkner                                  | 7.08          | 9.03                             |
| Champion                                 | 7.69          | 8.55                             |

Inside the 10 µs budget everywhere, with the matchup for every live Pokemon against the opposing active (up to 48 damage calcs). The second column adds resist berries, multi-hit, Triple Kick, Present and Beat Up; two runs of it moved Volkner and Champion by about 0.5 µs each way. Bigger teams cost more. Against a rollout (31-95 µs in the early fights) it's a small part of a leaf. `to_nn_input` from Python, which allocates its buffers, takes 12.7 µs in `benchmarks/results/2026-11-15_1540.md`; the search will call `encode` with its own buffers.

**The network kernels at the real widths** (`python -m benchmarks.run network`, `2026-11-15_1540.md`, one run). `benchmarks/network.py` now takes its input widths from the encoder (move 95, Pokemon 131, field 132) instead of the shell's 56 / 72 / 40:

| Move / Pokemon / hidden | Parameters | Full forward | Move part cached |
| ----------------------- | ---------- | ------------ | ---------------- |
| 32/64/128               | 80,775     | 22.0 µs      | 10.3 µs          |
| 48/96/192               | 159,559    | 35.5 µs      | 17.7 µs          |
| 64/128/256              | 263,943    | 49.3 µs      | 26.2 µs          |
| 96/192/384              | 549,511    | 83.7 µs      | 48.7 µs          |
| 128/256/512             | 937,479    | 122.7 µs     | 76.9 µs          |

The candidate went from 64k to 81k parameters and from 10.5 to 22 µs. With a 7-9 µs encode, Step 4's 30 µs per leaf holds for it only with the move part cached (about 18 µs), and a full forward is right at the limit. The flat MLP row is now on 6,264 inputs (1.67M parameters, 110 µs).

## Step 4, the leaf (2026-11-15)

`python -m benchmarks.run network`, `benchmarks/results/2026-11-15_1626.md`, one run, 7800X3D. `inference.evaluate` on random weights at 32/64/128 (144,423 packed floats), 30 sampled start states per split (full teams, everyone alive, the most work), each column the best round of an njit loop:

| Split    | Encode | Forward | Leaf (both) |
| -------- | ------ | ------- | ----------- |
| Roark    | 5.5 µs | 13.0 µs | 18.8 µs     |
| Gardenia | 6.7 µs | 14.1 µs | 21.3 µs     |
| Fantina  | 6.4 µs | 13.4 µs | 20.5 µs     |
| Maylene  | 6.1 µs | 13.1 µs | 19.8 µs     |
| Wake     | 7.0 µs | 14.0 µs | 21.6 µs     |
| Byron    | 6.9 µs | 14.2 µs | 21.7 µs     |
| Candice  | 6.7 µs | 14.2 µs | 21.4 µs     |
| Volkner  | 7.7 µs | 15.5 µs | 23.8 µs     |
| Champion | 9.0 µs | 17.0 µs | 27.0 µs     |

Inside the 30 µs budget everywhere. The forward takes 13-17 µs against the prototype's 9.5 µs with the move part cached, since the prototype skipped the moves entirely; here every move still runs its 27 dynamic features (48 x 27 x 32), and the species, ability and item rows are added. The same run's size table repeats Step 3's within noise (20.7 / 9.5 µs for the candidate). `dense_fastmath` moved 0.57 -> 0.77 µs with no code change.

## Step 2, whole-game baseline (2026-11-15)

`python -m benchmarks.run baseline --long`, `benchmarks/results/2026-11-15_1404.md` (per-battle results in `results/arena/`), 20 minutes on 8 pinned workers of the 7800X3D. Today's rollouts, wall clock per decision, the backend's stop rule, the most visited root action played. Bench set: `NeuralNetwork/data/bench_set.json`.

**Roark-split set before the filter**, 300 scenarios (40% against bosses, 60 of them Gym Leader Roark), same seeds for every budget. The stored set is now the filtered one below:

| Per decision | Win (95% CI) | Deaths/win | Value ± CI    | Paired vs 2 s  | Searched decisions | It/decision | µs/it | Stop rule fired | s/battle |
| ------------ | ------------ | ---------- | ------------- | -------------- | ------------------ | ----------- | ----- | --------------- | -------- |
| 0.02 s       | 67.0% (61-72) | 0.41      | 0.591 ± 0.051 | -0.058 ± 0.028 | 10.6               | 494         | 41    | 0%              | 0.2      |
| 0.1 s        | 70.0% (65-75) | 0.32      | 0.630 ± 0.051 | -0.018 ± 0.032 | 9.1                | 2,581       | 39    | 0%              | 0.9      |
| 0.5 s        | 71.0% (66-76) | 0.28      | 0.648 ± 0.050 | -0.001 ± 0.033 | 8.7                | 14,289      | 36    | 0.6%            | 4.4      |
| 2 s          | 72.3% (67-77) | 0.32      | 0.649 ± 0.049 | -              | 8.7                | 51,298      | 38    | 11.8%           | 16.9     |

- Past 0.5 s more time buys nothing measurable on this set. Only 0.02 s is clearly worse than 2 s.
- CVaR15 of value was 0.000 for every budget: more than 15% of the battles are losses, and a loss is worth 0. CVaR is no longer reported (your call, Step 1a already showed it didn't help).
- By fight at 2 s: Gym Leader Roark 33% won (13% at 0.02 s), Barry 2 40%, Barry 1, Dawn 1 and Lucas 1 90-95%, the other trainers 83%. Sampled teams are weaker than a prepared run's, most of all against Roark.

**Cost sample**, 12 scenarios per split (half bosses), 0.5 s and 2 s:

| Split    | Win 0.5 / 2 s | Searched decisions (2 s) | µs/it (2 s) | Stop rule (2 s) | s/battle 0.5 / 2 s | Battles/hour, 8 workers, 0.5 / 2 s |
| -------- | ------------- | ------------------------ | ----------- | --------------- | ------------------ | ---------------------------------- |
| Roark    | 83% / 67%     | 8.9                      | 40          | 11%             | 4.4 / 17.3         | 6,502 / 1,667                      |
| Gardenia | 33% / 33%     | 11.3                     | 39          | 11%             | 5.9 / 22.2         | 4,850 / 1,296                      |
| Fantina  | 50% / 50%     | 8.6                      | 31          | 14%             | 4.0 / 16.5         | 7,125 / 1,743                      |
| Maylene  | 50% / 50%     | 6.2                      | 33          | 18%             | 3.5 / 11.4         | 8,227 / 2,517                      |
| Wake     | 17% / 17%     | 14.5                     | 44          | 6%              | 7.4 / 28.9         | 3,886 / 996                        |
| Byron    | 33% / 42%     | 9.0                      | 35          | 8%              | 5.4 / 17.7         | 5,311 / 1,628                      |
| Candice  | 33% / 50%     | 11.8                     | 37          | 7%              | 5.0 / 23.5         | 5,767 / 1,226                      |
| Volkner  | 67% / 67%     | 10.1                     | 36          | 12%             | 5.5 / 19.2         | 5,221 / 1,501                      |
| Champion | 33% / 33%     | 11.2                     | 41          | 12%             | 5.6 / 21.7         | 5,174 / 1,324                      |

- **A late fight costs about what an early one does.** 31-44 µs per iteration in every split, 6-15 searched decisions per battle, no battle near the 300-decision cap. The Risks section's "several times slower" didn't happen: data and arena rates in Stage B are within 2x of Roark's.
- The stop rule (30,000 visits on a finished path) fires in 6-18% of 2 s decisions and almost never below that.
- 12 per split is too few for win rates (CIs of ±25 points). It was only for cost.

**The "nearly decided" check**: search at 2 s by the 32-rollout win share from the start.

| Rollout win share | Roark set: n | Search win | Search value | Cost sample: n | Search win | Search value |
| ----------------- | ------------ | ---------- | ------------ | -------------- | ---------- | ------------ |
| 0                 | 90           | 21.1%      | 0.147        | 62             | 12.9%      | 0.062        |
| over 0, to 0.1    | 29           | 75.9%      | 0.500        | 6              | 50.0%      | 0.354        |
| 0.1-0.5           | 49           | 91.8%      | 0.792        | 18             | 88.9%      | 0.664        |
| 0.5-0.9           | 51           | 98.0%      | 0.937        | 10             | 100.0%     | 0.953        |
| 0.9 to under 1    | 26           | 100.0%     | 0.980        | 4              | 100.0%     | 0.997        |
| 1                 | 55           | 100.0%     | 0.998        | 8              | 100.0%     | 0.944        |

- Rollouts read low, as expected: at 5% for rollouts the search wins 76%.
- The top is decided: from 0.9 up, search won all 93. 0.5-0.9 is 98-100% won.
- The bottom isn't: at 0 rollout wins the search still wins 13-21%, so a 0 doesn't mean lost. A third of the Roark set and over half of the cost sample start there.

**The filtered set (the stored one).** `benchmarks/results/2026-11-15_1438.md`, 25 minutes. `python -m NeuralNetwork.make_bench_set` redrew the set without the scenarios 32 rollouts win 90% or more of: 158 dropped, 150 of them from the 450 Roark draws. Still 40% bosses, 72 Gym Leader Roark.

| Per decision | Win (95% CI)  | Deaths/win | Value ± CI    | Paired vs 2 s  | Searched decisions | It/decision | µs/it | Stop rule fired | s/battle |
| ------------ | ------------- | ---------- | ------------- | -------------- | ------------------ | ----------- | ----- | --------------- | -------- |
| 0.02 s       | 50.0% (44-56) | 0.63       | 0.401 ± 0.050 | -0.109 ± 0.041 | 11.9               | 480         | 42    | 0%              | 0.2      |
| 0.1 s        | 58.0% (52-63) | 0.55       | 0.476 ± 0.050 | -0.034 ± 0.036 | 10.6               | 2,619       | 39    | 0%              | 1.1      |
| 0.5 s        | 58.0% (52-63) | 0.40       | 0.496 ± 0.051 | -0.014 ± 0.034 | 9.9                | 14,098      | 36    | 0.8%            | 5.0      |
| 2 s          | 59.0% (53-64) | 0.42       | 0.510 ± 0.052 | -              | 9.5                | 49,821      | 39    | 11.6%           | 18.5     |

- The filter does what it's for: the gap between budgets doubles (0.02 s against 2 s: -0.058 before, -0.109 now), so arms are easier to tell apart. Past 0.1 s the differences are still inside their CIs.
- Deaths per win fall from 0.63 to 0.42 with time, the clearest effect of a bigger budget.
- By fight at 2 s: Gym Leader Roark 39% won, Barry 2 33%, Barry 1 67%, Dawn 1 86%, Lucas 1 83%, the other trainers 68%.
- 13 Roark scenarios land at 0.9-1 in the report's own estimate: it reruns the 32 rollouts with other seeds, so scenarios near the line move across it.
- Cost sample, battles per hour on 8 workers: 3,000-6,400 at 0.5 s and 960-1,700 at 2 s per split.

**Bench set version 2 (the stored one).** `benchmarks/results/2026-11-15_2317.md`, 26 minutes. Redrawn with sampler version 2 (berries, wild held items, Pickup, gender ratios, levels capped at the split's Gym Leader), filtered the same way.

| Per decision | Win (95% CI)  | Deaths/win | Value ± CI    | Paired vs 2 s  | Searched decisions | It/decision | µs/it | Stop rule fired | s/battle |
| ------------ | ------------- | ---------- | ------------- | -------------- | ------------------ | ----------- | ----- | --------------- | -------- |
| 0.02 s       | 59.0% (53-64) | 0.71       | 0.463 ± 0.049 | -0.074 ± 0.033 | 11.9               | 487         | 42    | 0%              | 0.2      |
| 0.1 s        | 59.3% (54-65) | 0.63       | 0.479 ± 0.050 | -0.058 ± 0.033 | 11.3               | 2,590       | 39    | 0%              | 1.1      |
| 0.5 s        | 59.7% (54-65) | 0.51       | 0.499 ± 0.051 | -0.037 ± 0.029 | 10.5               | 14,065      | 36    | 1.1%            | 5.3      |
| 2 s          | 63.0% (57-68) | 0.45       | 0.537 ± 0.051 | -              | 10.1               | 50,787      | 38    | 12.5%           | 19.5     |

- Not comparable to version 1's numbers: other scenarios, a set that's easier at low budgets (0.02 s wins 59% against 50%) and more deaths per win.
- Every budget is now clearly worse than 2 s, 0.5 s included (-0.037 ± 0.029). Deaths per win fall from 0.71 to 0.45 with time.
- By fight at 2 s: Gym Leader Roark 36% won (20% at 0.02 s), Barry 2 58%, Barry 1 62%, Dawn 1 and Lucas 1 83-100%, the other trainers 72%.
- Cost sample, battles per hour on 8 workers: 2,400-8,400 at 0.5 s and 800-2,300 at 2 s per split.

## Step 5, data rates (2026-11-15)

`python -m NeuralNetwork.make_data {bringup|search} --minutes 10`, Roark split, 8 pinned workers on the 7800X3D, nothing else running. Sizes are the compressed shards (`np.savez_compressed`), against 18.7 KB raw per state.

| Mode                    | Battles | Won | States | States/battle | States/hour | Per 7-hour night | KB/state | Nearly decided dropped |
| ----------------------- | ------- | --- | ------ | ------------- | ----------- | ---------------- | -------- | ---------------------- |
| bring-up (16 rollouts)  | 265,645 | 26% | 4.05M  | 15.3          | 24.3M       | 170M             | 0.24     | 121,205 (31%)          |
| search, 1000 iterations | 6,466   | 61% | 72k    | 11.1          | 412k        | 2.9M             | 0.27     | 2,884 (31%)            |

- A night of search data is about 0.8 GB. Bring-up's 10 minutes were 951 MB, so it never needs a long run.
- A searched decision costs about 69 ms (26 s per shard of about 34 kept battles and 11 states each), so about 69 µs per iteration counting the dead-scenario check and the forced decisions, against 36-42 µs per iteration in the arena tables.
- Real outcomes by state in the search run: loss 41%, wins with 0-5 dead 29/14/8/5/2/1%. The search's own classes for the chosen action: loss 54%, 22/11/7/4/2/1%, so 1000 iterations of rollouts read lower than the battles end, like Step 2's check.
- Search at 1000 iterations wins 61% of fresh draws, against the bench set's 50% at 0.02 s (about 480 iterations) and 59% at 2 s. Different scenarios, so only roughly comparable.

## Step 6, training and Gate 1 (2026-11-16)

Data: `search_roark_1000`, sampler version 1, stopped by hand after 6 h of its 7: 5,529 shards, 190k battles, 2.10M states (1.89M training, 210k validation from 18,885 held-out battles). `python -m NeuralNetwork.make_model train` with the defaults (32/64/128, batch 1024, lr 2e-3 OneCycle over 20 epochs, patience 3), RTX 5070 Ti and 6 DataLoader workers, about 55 s per epoch on all the data. Gate 1 against 16 of today's rollouts on the held-out states: Brier 0.1820 and value error 0.1164 for rollouts. The rollout baseline took 4.4 min once, then 0.7 min per model. Reports in `.nn_data/models/<name>/gate1_search_roark_1000.md`, the night's log in `.nn_data/overnight_step6.log`.

| Model           | lam  | Train rows | Epochs (best) | Val CE | Brier  | Value err | Brier diff (95% CI)        | Value diff (95% CI)        | Calibrated | Gate 1 |
| --------------- | ---- | ---------- | ------------- | ------ | ------ | --------- | -------------------------- | -------------------------- | ---------- | ------ |
| lam050          | 0.5  | 1.89M      | 11 (8)        | 0.6312 | 0.0806 | 0.0452    | -0.0857 (-0.0881, -0.0833) | -0.0818 (-0.0837, -0.0800) | no         | fail   |
| lam075          | 0.75 | 1.89M      | 12 (9)        | 0.5773 | 0.0699 | 0.0372    | -0.0928 (-0.0955, -0.0901) | -0.0902 (-0.0923, -0.0882) | no         | fail   |
| lam100          | 1.0  | 1.89M      | 7 (4)         | 0.5659 | 0.0718 | 0.0376    | -0.0916 (-0.0946, -0.0885) | -0.0908 (-0.0930, -0.0885) | yes        | pass   |
| lam100_seed1    | 1.0  | 1.89M      | 9 (6)         | 0.5688 | 0.0711 | 0.0372    | -0.0916 (-0.0946, -0.0886) | -0.0918 (-0.0942, -0.0894) | no         | fail   |
| lam100_w48      | 1.0  | 1.89M      | 8 (5)         | 0.5698 | 0.0707 | 0.0375    | -0.0921 (-0.0953, -0.0889) | -0.0912 (-0.0936, -0.0887) | yes        | pass   |

Learning curve, lam 1.0, 32/64/128, the first share of the shards, the same validation set:

| Share | Train rows | Epochs (best) | Val CE | Brier  | Value err | Calibrated |
| ----- | ---------- | ------------- | ------ | ------ | --------- | ---------- |
| 5%    | 95k        | 7 (4)         | 0.6869 | 0.0981 | 0.0535    | no         |
| 10%   | 188k       | 5 (2)         | 0.6697 | 0.0953 | 0.0523    | no         |
| 25%   | 477k       | 9 (6)         | 0.6204 | 0.0799 | 0.0417    | no         |
| 50%   | 952k       | 7 (4)         | 0.5894 | 0.0756 | 0.0398    | yes        |
| 100%  | 1.89M      | 7 (4)         | 0.5659 | 0.0718 | 0.0376    | yes        |

- Every model beats 16 rollouts on both errors by a wide margin, even on 5% of the data: Brier about 0.07 against 0.18.
- lam: 1.0 has the lowest validation CE, 0.75 the lowest Brier, all within the seed-to-seed spread except 0.5. 0.5 and 0.75 are under-confident in the middle deciles (0.75: 54.5% predicted, 66.4% won), the search's pessimistic counts pulling them down. Neither ever passed calibration.
- Calibration is on the edge: the same settings with another seed fail it, at decile 4 (23.8% predicted, 32.8% won). lam100's worst decile is 2.5 points off.
- Seed spread on validation CE is about 0.003. The wider net (48/96/192) is inside it, so 32/64/128 isn't out of capacity.
- The curve hasn't flattened: each doubling from 25% gives about 0.025-0.03 CE. More data still helps.
- Every run stops early, best at epoch 2-9 of a 20-epoch OneCycle schedule, so the learning rate is still high when it stops: train loss falls under validation by 0.05 at lam 1.0.

**Shorter schedule** (2026-11-16, `.nn_data/schedule_check.log`): lam 1.0, 32/64/128, all the data, OneCycle over 6 or 8 epochs so it anneals before the end. 6-8 minutes each.

| Model        | Epochs (best) | Val CE | Brier  | Value err | Brier diff (95% CI)        | Value diff (95% CI)        | Worst decile | Gate 1 |
| ------------ | ------------- | ------ | ------ | --------- | -------------------------- | -------------------------- | ------------ | ------ |
| lam100_e6_s0 | 6 (6)         | 0.5284 | 0.0646 | 0.0334    | -0.0969 (-0.0999, -0.0939) | -0.0952 (-0.0974, -0.0929) | 4.4 points   | pass   |
| lam100_e6_s1 | 6 (6)         | 0.5293 | 0.0642 | 0.0334    | -0.0971 (-0.1002, -0.0941) | -0.0955 (-0.0979, -0.0932) | 3.3 points   | pass   |
| lam100_e8_s0 | 8 (8)         | 0.5306 | 0.0644 | 0.0335    | -0.0970 (-0.1001, -0.0940) | -0.0954 (-0.0977, -0.0930) | 3.7 points   | pass   |
| lam100_e8_s1 | 8 (8)         | 0.5342 | 0.0644 | 0.0336    | -0.0969 (-0.1000, -0.0938) | -0.0954 (-0.0977, -0.0930) | 3.3 points   | pass   |

- Annealing is worth more than anything else tried: validation CE 0.566 → 0.529, Brier 0.072 → 0.064, and every seed passes calibration.
- 6 epochs is as good as 8 and faster, so it's the default now (`make_model train`, lam 1.0 too). The learning curve above used the 20-epoch schedule; its slope should hold, its levels are about 0.035 CE too high.


## Step 7, Gate 2 Stage A (2026-11-16)

`python -m benchmarks.run gate2 --long` (`benchmarks/results/2026-11-16_1304.md`, raw battles in `results/arena/`),
26 minutes on 8 pinned workers. Model `lam100_e6_s0`, the 300 Roark-split bench scenarios, every arm on the same
scenarios and seeds, the backend's stop rule.

| Arm                        | Win (95% CI)  | Deaths/win | Value ± CI    | Searched | It/decision | µs/it |
| -------------------------- | ------------- | ---------- | ------------- | -------- | ----------- | ----- |
| rollouts 0.02 s            | 55.0% (49-61) | 0.65       | 0.443 ± 0.050 | 11.6     | 522         | 39    |
| rollouts 0.1 s             | 61.0% (55-66) | 0.55       | 0.508 ± 0.051 | 10.9     | 2,670       | 38    |
| rollouts 0.5 s             | 61.0% (55-66) | 0.50       | 0.515 ± 0.051 | 10.3     | 14,185      | 36    |
| rollouts 2.5 s             | 64.0% (58-69) | 0.42       | 0.553 ± 0.051 | 10.0     | 62,270      | 38    |
| network 0.02 s             | 56.7% (51-62) | 0.28       | 0.511 ± 0.053 | 14.5     | 564         | 36    |
| network 0.1 s              | 60.0% (54-65) | 0.39       | 0.526 ± 0.052 | 15.8     | 2,662       | 38    |
| network 0.5 s              | 61.3% (56-67) | 0.37       | 0.540 ± 0.052 | 14.8     | 13,274      | 39    |
| network 0.02 s, ROOT_C 0.3 | 55.3% (50-61) | 0.36       | 0.490 ± 0.053 | 13.2     | 587         | 35    |
| network 0.1 s, ROOT_C 0.3  | 60.0% (54-65) | 0.42       | 0.522 ± 0.052 | 15.8     | 2,790       | 36    |

| Arm                        | Paired value diff vs rollouts, same budget | Gate 2 | Speed multiple (interpolated) |
| -------------------------- | ------------------------------------------ | ------ | ----------------------------- |
| network 0.02 s             | +0.069 ± 0.043                             | pass   | 10.3x                         |
| network 0.1 s              | +0.018 ± 0.036                             | fail   | 8.0x                          |
| network 0.5 s              | +0.025 ± 0.039                             | fail   | 2.9x                          |
| network 0.02 s, ROOT_C 0.3 | +0.048 ± 0.041                             | pass   | 3.2x                          |
| network 0.1 s, ROOT_C 0.3  | +0.014 ± 0.037                             | fail   | 6.9x                          |

- Passes at 0.02 s only. At 0.1 and 0.5 s the difference is positive but its CI includes 0.
- The speed multiples aren't reliable: rollouts barely move from 0.1 to 0.5 s (0.508 → 0.515), so a small value
  gain interpolates to a large multiple, and each mean's own CI is ±0.05.
- The gain is in deaths, not wins: deaths per win 0.28-0.39 against 0.42-0.65, win rates within a point or two.
  The network arms also search more decisions per battle (15 against 11), so their battles run longer.
- A network leaf costs about what a Roark-split rollout does (36-39 µs per iteration either way), so the network
  doesn't buy iterations here; it only changes what each one is worth.
- By fight, the gain is mostly Roark 1 (70 scenarios: value 0.20-0.25 against 0.08-0.20). "Other trainers" (189)
  are level with rollouts, 0.62-0.64 against 0.57-0.65.
- ROOT_C 0.3 is worse than 1.2 with the network at both budgets, unlike Step 1a's rollout result.

**By difficulty** (the same battles, bucketed by the baseline's 32-rollout win share from the start, independent
seeds). Paired value difference, network against rollouts at the same budget:

| Rollout win share      | n   | 0.02 s         | 0.1 s          | 0.5 s          | 2.5 s rollouts' value |
| ---------------------- | --- | -------------- | -------------- | -------------- | --------------------- |
| 0 (rollouts never win) | 117 | +0.055 ± 0.057 | +0.017 ± 0.044 | +0.020 ± 0.043 | 0.13                  |
| up to 0.1              | 41  | +0.222 ± 0.168 | +0.052 ± 0.148 | +0.059 ± 0.158 | 0.49                  |
| 0.1-0.5                | 63  | +0.051 ± 0.115 | +0.040 ± 0.096 | +0.058 ± 0.121 | 0.85                  |
| over 0.5               | 79  | +0.023 ± 0.058 | -0.018 ± 0.053 | -0.011 ± 0.043 | 0.97                  |

Easy fights have nothing left to gain and hopeless ones barely move: the gain is in the contested middle.

**Contested set** (2026-11-16, `python -m benchmarks.run gate2c --long`, `benchmarks/results/2026-11-16_1355.md`,
12 minutes). `NeuralNetwork/data/contested_set.json`: 300 Roark-split scenarios whose 32-rollout win share is above
0 and at most 0.5 (your call, defined before the run), from 1,327 draws, none in the bench set.

| Arm            | Win (95% CI)  | Deaths/win | Value ± CI    | Searched | It/decision | µs/it |
| -------------- | ------------- | ---------- | ------------- | -------- | ----------- | ----- |
| rollouts 0.1 s | 81.7% (77-86) | 0.78       | 0.622 ± 0.042 | 11.9     | 2,406       | 42    |
| rollouts 0.5 s | 83.7% (79-87) | 0.61       | 0.673 ± 0.042 | 10.9     | 12,900      | 39    |
| network 0.1 s  | 82.0% (77-86) | 0.43       | 0.706 ± 0.044 | 20.3     | 2,514       | 41    |
| network 0.5 s  | 86.0% (82-89) | 0.34       | 0.755 ± 0.041 | 18.8     | 12,005      | 43    |

- Paired against rollouts at the same budget: +0.084 ± 0.050 at 0.1 s, +0.082 ± 0.047 at 0.5 s. Both pass.
- Network 0.1 s against rollouts 0.5 s: +0.033 ± 0.049. At least as good with a fifth of the time, so the speed
  multiple is about 5x or more, though that CI includes 0.
- By difficulty: up to 0.1 gains +0.116 / +0.085 (118), 0.1-0.5 +0.064 / +0.080 (182).
- Still mostly deaths: 0.34-0.43 per win against 0.61-0.78. Roark 1 gains the most (value 0.56-0.61 against
  0.28-0.37, 34 scenarios). Network battles again search more decisions (19-20 against 11-12).
