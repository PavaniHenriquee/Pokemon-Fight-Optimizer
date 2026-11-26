# Neural network: measurements

Moved out of `NN_PLAN.md` on 2026-11-14 to keep it short. Read this when a step needs a number.

**These tables are the early-game baseline.** Four fights at level 12-18, measured 2026-11-05 and 2026-11-06, before the engine ran the whole game. Their win rates and deaths still describe those four fights under Step 1a's values. Their timings are older than the engine's growth (next section), and nothing here covers a fight past Roark. Step 2 in `NN_PLAN.md` measures the whole-game baseline that replaces them.

In the text below, "Design decisions" is the list in the old plan, now in `docs/NN_LOG.md`, and "Step 1a" is in `docs/NN_LOG.md`.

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

## Step 6, Gate 1 Stage B (2026-11-20)

Data: `search_all_1000`, sampler version 3 (worths, 60% set teams), all 9 splits, stopped at 7.0M states after
about 14 h: 16,854 shards, about 675k battles, 6.32M training rows, 703,140 validation rows from 67,610 held-out
battles. `make_model train` defaults (lam 1.0, 6 epochs, batch 1024), the first share of the shards, the same
validation set. Training took 5.2 min (5%) to 16.4 min (100%), about 2.7 min per epoch on all the data. The
16-rollout baseline took 262 s once, then about 3 min per model. Gate 1 against it: Brier 0.1236, value error
0.0661. Reports in `.nn_data/models/<name>/gate1_search_all_1000.md`, the chain's log in
`.nn_data/stage_b_curve.log`. The worth isn't encoded yet and the head is still the 7-class one.

| Model       | Widths    | Train rows | Val CE | Brier  | Value err | Train loss | Splits passing | Worst decile (split) |
| ----------- | --------- | ---------- | ------ | ------ | --------- | ---------- | -------------- | -------------------- |
| all_share05 | 32/64/128 | 318k       | 0.5647 | 0.0863 | 0.0381    | 0.5010     | 4 of 9         | 8.7 (Gardenia)       |
| all_share1  | 32/64/128 | 634k       | 0.5377 | 0.0799 | 0.0348    | 0.4519     | 4 of 9         | 10.9 (Byron)         |
| all_share25 | 32/64/128 | 1.58M      | 0.5063 | 0.0716 | 0.0313    | 0.4363     | 4 of 9         | 8.3 (Byron)          |
| all_share5  | 32/64/128 | 3.16M      | 0.4863 | 0.0671 | 0.0294    | 0.4299     | 7 of 9         | 6.2 (Gardenia)       |
| all_100     | 32/64/128 | 6.32M      | 0.4659 | 0.0637 | 0.0282    | 0.4346     | 8 of 9         | 5.3 (Byron)          |
| all_w48     | 48/96/192 | 6.32M      | 0.4719 | 0.0637 | 0.0282    | 0.4201     | 6 of 9         | 5.7 (Gardenia)       |

`all_100` per split (worst decile: predicted minus won, in points):

| Split    | Battles | Won | Brier net | Brier rollouts | Value err net | Value err rollouts | Worst decile | Gate 1 |
| -------- | ------- | --- | --------- | -------------- | ------------- | ------------------ | ------------ | ------ |
| All      | 67,610  | 36% | 0.0637    | 0.1236         | 0.0282        | 0.0661             | -2.1         | pass   |
| Roark    | 6,035   | 57% | 0.0770    | 0.1761         | 0.0421        | 0.1305             | -2.9         | pass   |
| Gardenia | 7,255   | 29% | 0.0527    | 0.0954         | 0.0237        | 0.0549             | -3.8         | pass   |
| Fantina  | 7,243   | 35% | 0.0676    | 0.1289         | 0.0275        | 0.0614             | -3.9         | pass   |
| Maylene  | 7,094   | 40% | 0.0727    | 0.1347         | 0.0343        | 0.0745             | +3.3         | pass   |
| Wake     | 7,927   | 33% | 0.0496    | 0.0979         | 0.0242        | 0.0617             | -2.0         | pass   |
| Byron    | 7,853   | 39% | 0.0749    | 0.1651         | 0.0335        | 0.0747             | +5.3         | fail   |
| Candice  | 7,765   | 34% | 0.0630    | 0.1174         | 0.0285        | 0.0596             | -1.4         | pass   |
| Volkner  | 7,564   | 32% | 0.0544    | 0.0951         | 0.0237        | 0.0536             | -2.1         | pass   |
| Champion | 8,874   | 28% | 0.0644    | 0.1111         | 0.0213        | 0.0412             | +2.9         | pass   |

- Every model beats 16 rollouts on Brier and value error in every split, with every CI below 0, even on 5% of
  the data. Every failure is calibration.
- The curve hasn't flattened. Per doubling from 25%: CE 0.020, Brier 0.004, value error 0.0015. That's
  smaller than Stage A's 0.025-0.03 CE, and value error flattens first.
- The gap between train loss and validation shrinks from 0.06-0.09 to 0.03 at 100%, and the train loss stops
  falling (0.430 at 50%, 0.435 at 100%). The more data, the closer 32/64/128 gets to what it can fit.
- The wider net has the lower train loss (0.420) and the worse validation CE (0.472 against 0.466), with the
  same Brier and value error. At 7M states it overfits, so capacity isn't the limit yet.
- Calibration per split: a split has about 7,000 battles, and a battle's states share one outcome. If they
  all fell in one decile, its won share would move by about ±3.5 points (95%) from noise alone. They spread
  over several deciles, so the real noise is smaller, but not by much. Byron's 5.3 at decile 7 (the predicted
  win too high) and the wider net's misses are close to that size. Stage A saw a 4-point miss from the seed
  alone.

## WORTH_PLAN Step 7, the who head, Gate 1 (2026-11-20)

Data: `search_all_1000` restarted on the same sampler and stopped at 10.0M states: 23,998 shards, 9.00M training
rows, 999,452 validation rows from 96,171 held-out battles. The held-out set grew with the data, so it isn't
`all_100`'s set. `who_all`: 32/64/128 with a 32-wide who head, worth as a Pokemon input, `make_model train`
defaults, 220 s per epoch (22.8 min), best at epoch 6. Gate 1 took 5.7 min, 50 s of it for the 16-rollout cache
of the 6,696 new shards. Report in `.nn_data/models/who_all/gate1_search_all_1000.md`, the chain's log in
`.nn_data/stage_b_who.log`.

| Model   | Train rows | Val CE | Who nll | Brier  | Splits passing | Worst decile (split) |
| ------- | ---------- | ------ | ------- | ------ | -------------- | -------------------- |
| all_100 | 6.32M      | 0.4659 |         | 0.0637 | 8 of 9         | 5.3 (Byron)          |
| who_all | 9.00M      | 0.4540 | 0.1363  | 0.0617 | 9 of 9         | 4.0 (Roark)          |

`who_all` per split. Value error is against each battle's real worth-weighted value (`trainset.real_values`), so
it isn't comparable with `all_100`'s (worth 100, the old class values). Death Brier is over each live Pokemon of
mine, dead at the end of a won battle or not; it's reported, not gated.

| Split    | Battles | Won | Brier net | Brier rollouts | Value err net | Value err rollouts | Death Brier net | Death Brier rollouts | Worst decile | Gate 1 |
| -------- | ------- | --- | --------- | -------------- | ------------- | ------------------ | --------------- | -------------------- | ------------ | ------ |
| All      | 96,171  | 36% | 0.0617    | 0.1230         | 0.0331        | 0.0900             | 0.0540          | 0.0756               | -1.8         | pass   |
| Roark    | 8,604   | 57% | 0.0736    | 0.1726         | 0.0474        | 0.1624             | 0.0617          | 0.0951               | -4.0         | pass   |
| Gardenia | 10,341  | 28% | 0.0505    | 0.0911         | 0.0281        | 0.0743             | 0.0386          | 0.0542               | -3.3         | pass   |
| Fantina  | 10,347  | 35% | 0.0632    | 0.1262         | 0.0310        | 0.0820             | 0.0517          | 0.0700               | -3.5         | pass   |
| Maylene  | 10,059  | 40% | 0.0695    | 0.1374         | 0.0396        | 0.1021             | 0.0630          | 0.0871               | +2.0         | pass   |
| Wake     | 11,261  | 33% | 0.0503    | 0.0988         | 0.0271        | 0.0815             | 0.0452          | 0.0667               | -1.7         | pass   |
| Byron    | 11,141  | 40% | 0.0728    | 0.1662         | 0.0412        | 0.1061             | 0.0673          | 0.0947               | +3.5         | pass   |
| Candice  | 11,064  | 34% | 0.0628    | 0.1171         | 0.0346        | 0.0835             | 0.0583          | 0.0783               | -2.1         | pass   |
| Volkner  | 10,731  | 32% | 0.0530    | 0.0959         | 0.0263        | 0.0728             | 0.0479          | 0.0664               | -2.1         | pass   |
| Champion | 12,623  | 28% | 0.0629    | 0.1115         | 0.0268        | 0.0643             | 0.0559          | 0.0742               | -2.1         | pass   |

- Gate 1 Stage B passes in every split. Every Brier and value-error CI is below 0, and the net beats the rollouts
  on death Brier in every split too.
- CE fell 0.012 for 1.42x the rows, on a bigger held-out set. The curve's 0.020 per doubling predicts 0.010,
  so the worth input and the who head didn't hurt the class head.
- Byron's miss went from +5.3 to +3.5. Roark's worst decile got worse (-2.9 to -4.0, the net too low at 25%),
  within the noise the Stage B section estimates.
- The rollouts' value error is 0.090 against the worth-aware value (0.066 against the old class values). The
  target is new, so neither number compares with the old one.

Leaf cost, `benchmarks.run quick` right after (report `benchmarks/results/2026-11-20_2045.md`, random weights,
32/64/128, background 0-7%): the forward is 2.7-3.0 µs slower than on 2026-11-19 in every split (+17-21%, the
who head), and `leaf_value` adds 0.5-0.7 µs over evaluate for the set enumeration. `leaf_value` costs 22.1 µs
(Roark) to 30.7 µs (Champion), against the 30 µs budget.

## Gate 2 Stage B, the who head (2026-11-20)

`python -m benchmarks.run gate2c --long` with `who_all`: report `benchmarks/results/2026-11-20_2112.md`, battles
in `benchmarks/results/arena/2026-11-20_2112.json`. The contested set now holds 300 scenarios per split
(`make_bench_set --contested`, a seed per split, 1,324-1,525 draws per split, Roark's 300 unchanged). Network
against rollouts at 0.1 and 0.5 s per decision, 8 pinned workers, 88 minutes for 10,800 battles. Background load
at the start 18% (the smoke run had just ended).

Network minus rollouts at the same budget, paired. Death cost is win minus value (deaths, worth, turn penalty
and floor), so value = wins - death cost.

| Split    | Value 0.1 s    | Value 0.5 s    | Wins 0.1 s | Wins 0.5 s | Death cost 0.1 s | Death cost 0.5 s | Gate 2 0.1 / 0.5 s |
| -------- | -------------- | -------------- | ---------- | ---------- | ---------------- | ---------------- | ------------------ |
| Roark    | +0.083 ± 0.052 | +0.003 ± 0.053 | +0.020     | -0.073     | -0.063           | -0.076           | pass / fail        |
| Gardenia | +0.077 ± 0.054 | +0.021 ± 0.055 | +0.003     | -0.050     | -0.073           | -0.071           | pass / fail        |
| Fantina  | +0.133 ± 0.050 | +0.074 ± 0.055 | +0.040     | +0.013     | -0.093           | -0.060           | pass / pass        |
| Maylene  | +0.013 ± 0.053 | -0.017 ± 0.055 | -0.033     | -0.087     | -0.046           | -0.070           | fail / fail        |
| Wake     | +0.085 ± 0.053 | +0.049 ± 0.055 | -0.003     | -0.037     | -0.088           | -0.086           | pass / fail        |
| Byron    | +0.051 ± 0.051 | +0.065 ± 0.044 | -0.020     | -0.020     | -0.071           | -0.085           | fail / pass        |
| Candice  | +0.000 ± 0.053 | +0.048 ± 0.051 | -0.040     | -0.007     | -0.040           | -0.054           | fail / fail        |
| Volkner  | +0.038 ± 0.052 | +0.039 ± 0.049 | -0.027     | -0.017     | -0.064           | -0.055           | fail / fail        |
| Champion | +0.065 ± 0.049 | +0.081 ± 0.048 | -0.023     | -0.010     | -0.088           | -0.091           | pass / pass        |
| All      | +0.060 ± 0.017 | +0.040 ± 0.017 | -0.009     | -0.032     | -0.070           | -0.072           | pass / pass        |

- Overall Gate 2 passes at both budgets. Per split, 5 of 9 pass at 0.1 s and 3 of 9 at 0.5 s, and no split is
  significantly below 0.
- The gain is all in deaths. The death cost is lower in every split at both budgets (All: -0.070 ± 0.012 and
  -0.072 ± 0.011), and the worth lost per win drops in every split (Roark 0.5 s: 43 to 19). Wins are level at
  0.1 s (-0.009 ± 0.019) and 3.2 points lower at 0.5 s (-0.032 ± 0.018).
- From 0.1 to 0.5 s rollouts gain 4.3 points of wins (74.3% to 78.6%) and value 0.050; the network gains 2.0
  points (73.4% to 75.4%) and 0.030. Roark to Wake, the network's value barely moves with 5x the time (Roark
  0.718 to 0.706); Byron to Champion it gains 0.04-0.08.
- A split's CI is about ±0.05. At the pooled effect, one split passes with probability 0.64 at 0.1 s and 0.37 at
  0.5 s. At 0.5 s the splits don't differ beyond noise (Cochran's Q 12.0 on 8 df, p 0.15); at 0.1 s they do
  (Q 19.2, p 0.014: Fantina +0.133 high, Maylene +0.013 and Candice +0.000 low).
- Network battles take more decisions (15.9 against 11.7 at 0.1 s). From Byron on, an iteration with the
  network costs more than a rollout (Candice 42 against 32 µs, Volkner 48 against 34 at 0.1 s), so it gets
  19-27% fewer iterations there (3% in Roark).
- Stage A's Roark numbers (+0.082 ± 0.047 at 0.5 s) were on the version 2 contested set with another model,
  so they don't compare with Roark's +0.003 here.

## Gate 2 at the app's search length (2026-11-21)

`python -m benchmarks.run gate2app --long` with `who_all`: report `benchmarks/results/2026-11-20_2331.md`, battles
in `benchmarks/results/arena/2026-11-20_2331.json`. The first 100 contested scenarios of each split (900), 10 s
per decision (about 150k iterations, like a search in the app), 8 pinned workers, 6.6 hours for 1,800 battles.
Background load at the start 22%. The 0.1 and 0.5 s numbers below are the same 900 scenarios in the 2026-11-20
gate2c run.

Network minus rollouts at 10 s, paired (value = wins - death cost, as above), and Gate 2 per split on these 900
at the three budgets.

| Split    | Value 10 s     | Wins 10 s | Death cost 10 s | Gate 2 0.1 / 0.5 / 10 s |
| -------- | -------------- | --------- | --------------- | ----------------------- |
| Roark    | -0.010 ± 0.089 | -0.050    | -0.040          | pass / fail / fail      |
| Gardenia | +0.007 ± 0.095 | -0.030    | -0.037          | fail / fail / fail      |
| Fantina  | +0.098 ± 0.078 | +0.000    | -0.098          | pass / pass / pass      |
| Maylene  | +0.124 ± 0.080 | +0.080    | -0.044          | fail / fail / pass      |
| Wake     | +0.040 ± 0.086 | +0.010    | -0.030          | pass / fail / fail      |
| Byron    | +0.111 ± 0.078 | +0.030    | -0.081          | fail / pass / pass      |
| Candice  | +0.055 ± 0.096 | +0.080    | +0.025          | fail / fail / fail      |
| Volkner  | +0.097 ± 0.090 | +0.050    | -0.047          | pass / fail / pass      |
| Champion | +0.078 ± 0.082 | +0.040    | -0.038          | fail / fail / fail      |
| All      | +0.067 ± 0.029 | +0.023    | -0.043          | pass / pass / pass      |

All 900 by budget, rollouts / network. Clean wins: battles won with no deaths, as a share of all battles.

| Budget | It/decision       | Value         | Paired value   | Wins          | Deaths/win  | Worth lost/win | Clean wins    |
| ------ | ----------------- | ------------- | -------------- | ------------- | ----------- | -------------- | ------------- |
| 0.1 s  | 2,562 / 2,168     | 0.537 / 0.607 | +0.069 ± 0.031 | 72.7% / 71.8% | 1.09 / 0.71 | 77 / 36        | 27.1% / 38.0% |
| 0.5 s  | 13,604 / 12,312   | 0.596 / 0.632 | +0.036 ± 0.030 | 76.3% / 74.3% | 0.92 / 0.65 | 63 / 34        | 33.8% / 42.1% |
| 10 s   | 149,760 / 154,212 | 0.606 / 0.672 | +0.067 ± 0.029 | 76.3% / 78.7% | 0.85 / 0.62 | 55 / 32        | 34.2% / 45.4% |

- Gate 2 passes overall at 10 s, +0.067 ± 0.029, the same size as at 0.1 s (+0.069). 4 of 9 splits pass alone
  and 8 of 9 are above 0; Roark is lowest (-0.010 ± 0.089). With 100 per split a split's CI is ±0.08-0.10,
  wider than the effect.
- The gap doesn't shrink with time: the gap at 10 s minus the gap at 0.5 s is +0.031 ± 0.041, minus the gap at
  0.1 s -0.003 ± 0.041. The 0.5 s loss of wins (3.2 points on the 2,700) isn't there at 10 s: +2.3 ± 3.0 points.
- Rollouts stop improving after 0.5 s: 10 s minus 0.5 s is +0.010 ± 0.029 in value and 0.0 points of wins. The
  network keeps improving: +0.041 ± 0.029 and 4.4 points. The network at 0.1 s matches rollouts at 10 s in value
  (+0.001 ± 0.030) with 4.5 points fewer wins and fewer deaths.
- The death cost is 0.043 ± 0.018 lower (0.06-0.08 at the short budgets): deaths per win 0.85 to 0.62, worth lost
  per win 55 to 32, clean wins 34.2% to 45.4%. Candice is the one split where it's higher (+0.025 ± 0.063), with
  8 points more wins.
- Network battles take more decisions, 15.1 against 10.5 (wins 14.9 against 10.8, losses 15.8 against 9.4), and
  the stop rule fires on 23.7% of the network's decisions against 34.9%. The network searched 32.1 hours over
  the 900 battles, rollouts 20.0. Iterations per decision are about level at this length.

## Why network battles take more decisions (2026-11-21)

Scratch replays (not in the repo): gate2app's 900 scenarios, both arms at 2,500 iterations per decision instead of
a clock (the backend's loop and stop rule, gate2's seeds, so the battles repeat exactly), every decision logged,
then replayed again with `who_all`'s estimate of every decision state. At this budget network battles take 16.2
decisions against 11.4, about the same gap as at 0.1-10 s. Value +0.041, wins 72.8% against 76.6%.

Per battle, network minus rollouts, paired:

| Per battle    | Rollouts | Network | Difference   |
| ------------- | -------- | ------- | ------------ |
| Decisions     | 11.38    | 16.16   | +4.78 ± 0.98 |
| Damaging move | 6.90     | 8.05    | +1.15 ± 0.32 |
| Status move   | 1.52     | 4.17    | +2.65 ± 0.53 |
| Switch        | 1.73     | 2.89    | +1.16 ± 0.34 |
| After a faint | 1.17     | 1.00    | -0.17 ± 0.08 |

- The extra decisions are extra turns (+4.87 turns), played slower: 0.055 of the foe's party HP dealt per turn
  against 0.079, 0.038 taken against 0.055, 6.2 turns per foe KO against 4.3. The status moves that grow most
  are defensive or stalling: Protect 34 per 100 battles against 12, Rest 26 against 7, Substitute 19 against 10,
  Synthesis 14 against 4, Endure 11 against 3, Recover 9 against 1, plus sleep, accuracy and evasion moves
  (Hypnosis, Flash, Double Team, Sleep Powder). 31% of the network's switches go back to the Pokemon it left
  within 3 decisions, against 19%.
- It's a tail. The median battle is 11 decisions against 10. 62 network battles go past 40 decisions (18 with
  rollouts), 8 past 100 (none), and without the 62 the gap is 1.7 decisions. 11% of network battles have 10+
  decisions in a row that don't hurt the foe, against 3%.
- The tail loses. In those 99 battles the network wins 55% where rollouts win 84% of the same scenarios (paired
  value -0.139 ± 0.093). In the other 792 the network is ahead by +0.063 ± 0.032.
- The network overrates the positions its own search picks, and more the longer the stall. Its win estimate at
  each decision against how the battle ended:

| Played by | No-damage run so far | Decisions | Estimated win | Real win |
| --------- | -------------------- | --------- | ------------- | -------- |
| Rollouts  | 0                    | 5,712     | 75.3%         | 80.7%    |
| Rollouts  | 3-5                  | 845       | 50.5%         | 61.9%    |
| Rollouts  | 10+                  | 232       | 46.5%         | 64.7%    |
| Network   | 0                    | 6,521     | 80.2%         | 75.6%    |
| Network   | 3-5                  | 1,646     | 75.0%         | 61.2%    |
| Network   | 6-9                  | 753       | 77.3%         | 55.4%    |
| Network   | 10+                  | 1,604     | 88.4%         | 54.1%    |

- On positions rollouts reach the network is a little pessimistic everywhere (it predicts the 1000-iteration
  rollout search, which plays worse than this one). On positions its own search reaches it is optimistic, by
  34 points 10+ decisions into a stall. The search keeps choosing moves into positions whose estimate is too
  high, and stall moves lead to positions the training data rarely has (its rollout search plays few of them).
- The turn penalty isn't it: the network's estimate in those stalls is 0.24 too high in value, against 0.0005 a
  turn of penalty.

## How much data: the noise floor and a doubling in play (2026-11-21)

Scratch measurements (not in the repo), for Step 8's generation size.

The floor: 630 held-out positions of `search_all_1000` (70 per split), each played on 16 times by the data player
(search at 1000 iterations, datagen's play) with fresh seeds. The replays win 34.9%, the stored outcomes 34.0%.

| On these positions                                   | Brier  | Value error |
| ---------------------------------------------------- | ------ | ----------- |
| `who_all` against the stored outcome                 | 0.0659 | 0.0329      |
| Floor: the outcome's own noise, no network beats it  | 0.0438 | 0.0245      |
| `who_all` against the real chance (noise taken out)  | 0.0217 | 0.0112      |

- About a third of `who_all`'s Brier is learnable, the rest is luck in the outcomes. Its win estimate is off
  from the real chance by about 15 points (rms), its value by about 0.11.
- Stage B's learning curve (the `all_*` models, Step 6 Gate 1 Stage B) fitted with a floor, `L = floor + a n^-b`,
  puts the floors at 0.0455 (Brier) and 0.0238 (value error), close to the measured ones. Its gains per doubling
  are shrinking: Brier 0.0064, 0.0063, 0.0045, 0.0034, value error 0.0033, 0.0027, 0.0019, 0.0012, from 5% to
  100%. CE stays near 0.020. On the fit, each doubling now removes about 15% of the learnable Brier, and halving
  it takes about 13 times the data.

A doubling in play: `who_share25` and `who_share5`, `who_all`'s settings on the first 25% and 50% of the shards
(13-14 minutes each), against `who_all` on the whole contested set (2,700) at 2,500 iterations per decision,
gate2's seeds, paired.

| Model         | Train rows | Val CE | Brier  | Win   | Value | Deaths/win | Turns |
| ------------- | ---------- | ------ | ------ | ----- | ----- | ---------- | ----- |
| `who_share25` | 2.25M      | 0.4895 | 0.0682 | 70.0% | 0.585 | 0.72       | 15.9  |
| `who_share5`  | 4.50M      | 0.4699 | 0.0647 | 71.1% | 0.596 | 0.71       | 16.0  |
| `who_all`     | 9.00M      | 0.4540 | 0.0617 | 73.6% | 0.618 | 0.69       | 15.7  |

- 25% to 50%: value +0.011 ± 0.018, wins +1.1 ± 2.0 points. 50% to 100%: +0.022 ± 0.017, +2.4 ± 1.9. So a
  doubling is worth about +0.016 in play, nearly all of it wins.
- Turns per battle don't move with the data (15.9, 16.0, 15.7): more data of the same kind doesn't fix the stalls.
  At this budget the stall battles cost about 0.015 of value over the whole set (-0.139 in 11% of battles),
  about one doubling's worth.

## Step 8a, data from the network's search (2026-11-21)

`python -m NeuralNetwork.make_data search --split all --model who_all --first-seed 1100000000 --minutes 10
--name measure_search_1000_who_all`: 1000 iterations per decision with `who_all` at the leaves, 8 pinned
workers, the PC in light use. 193 s to compile first. Against Stage B's rollout run (`search_all_1000.log`):

| Leaves   | Battles/h | States/battle | States/h | Won | KB/state | Nearly decided dropped |
| -------- | --------- | ------------- | -------- | --- | -------- | ---------------------- |
| Rollouts | 46k       | 10.4          | 476k     | 38% | 0.31     | 20%                    |
| who_all  | 43k       | 13.5          | 572k     | 40% | 0.31     | 20%                    |

- A night of 7 hours is about 4.0M states and 300k battles.
- More states per battle, not more battles: the median battle keeps 10 rows, the longest 178 (a stall, 0 cut
  off at 300 decisions). Rows of one battle share its outcome, so battles are the real sample size.
- `q` is above 0 somewhere in 98% of rows. The rest are positions every searched action rates 0.

`who_all` on its own play, `gate.onpolicy_calibration` on the held-out rows of `measure_search_1000_who_all`
(9,910 states of 726 battles, fresh draws on every split): calibration error 9.7 points. On rollout-search
positions (Gate 1, `search_all_1000`) every decile is within 4.0.

| Decile | 1   | 2   | 3   | 4    | 5    | 6    | 7    | 8    | 9    | 10    |
| ------ | --- | --- | --- | ---- | ---- | ---- | ---- | ---- | ---- | ----- |
| Est.   | 0.0 | 0.5 | 5.6 | 23.8 | 53.9 | 78.8 | 92.4 | 97.6 | 99.6 | 100.0 |
| Won    | 0.1 | 1.7 | 7.2 | 14.9 | 30.6 | 54.9 | 82.3 | 84.9 | 87.4 | 96.8  |

- Overconfident wherever it isn't near 0, by 9-24 points in deciles 4-9. By the run of decisions that didn't
  hurt the foe: 0, 55% estimated against 47% won; 3-5, 49% against 37%; 10+, 79% against 70%. On these fresh
  draws the gap is about the same at every run length, where the contested replay at 2,500 iterations had it
  growing to 34 points.
- The positions its search picks are the ones it overrates. Its play is still better than rollouts' (Gate 2), so
  this is the estimate's bias on its own path, and it's what the app shows.

## Step 8, the loop's generations

`python -m NeuralNetwork.loop`, reports in `.nn_data/loop/gen<k>/report.md`. Arena: the whole contested set at 2,500 iterations per decision, paired against the generation's player. Stalled: battles with 10+ decisions in a row that didn't hurt the foe. Calibration error: points, on the generation's held-out rows.

| Gen | Ended | Player | States | Chosen | Value vs player | Stalled (chosen / player) | Cal. error (chosen / player) | Kept | Gate 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-11-21 | who_all | 4.0M | loop_gen1 | +0.016 ± 0.018 | 8.2% / 9.7% | 3.8 / 11.8 | yes |  |
| 2 | 2026-11-22 | loop_gen1 | 3.6M | loop_gen2 | -0.014 ± 0.017 | 7.4% / 8.2% | 2.3 / 4.7 | no | +0.016 ± 0.018 stop |

## Step 8, the loop's generations on 13,500 arena scenarios

`python -m NeuralNetwork.loop`, reports in `.nn_data/loop/gen<k>/report.md`. Arena: the contested set and `contested_extra.json` at 2,500 iterations per decision, paired against the generation's player (`--redecide` rows: a generation decided again on this set). Stalled: battles with 10+ decisions in a row that didn't hurt the foe. Calibration error: points, on the generation's held-out rows.

| Gen | Ended | Player | States | Chosen | Value vs player | Stalled (chosen / player) | Cal. error (chosen / player) | Kept | Gate 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-11-22 | who_all | 4.0M | loop_gen1 | +0.014 ± 0.008 | 7.8% / 10.2% | 3.8 / 11.8 | yes |  |
| 2 | 2026-11-22 | loop_gen1 | 3.6M | loop_gen2 | -0.000 ± 0.008 | 7.8% / 7.8% | 2.3 / 4.7 | no | +0.014 ± 0.008 go on |
| 3 | 2026-11-23 | loop_gen1 | 3.9M | loop_gen3 | +0.005 ± 0.008 | 7.7% / 7.8% | 1.4 / 4.2 | yes | +0.005 ± 0.008 stop |

## Step 8g, a wider network on the loop's window (2026-11-23)

`loop_gen3`'s data (the base and generations 1-3: 19.4M training rows, 2.16M held out), settings and seed, with
`make_model train --widths 48,96,192`. Best epoch by ce + who on the same held-out rows. Calibration error: points,
on generation 3's held-out rows.

| Model           | Widths    | Best epoch | Val CE | Who    | Brier  | Value error | CE + who | Cal. error |
| --------------- | --------- | ---------- | ------ | ------ | ------ | ----------- | -------- | ---------- |
| `loop_gen3`     | 32/64/128 | 6          | 0.5569 | 0.1520 | 0.0812 | 0.0476      | 0.7089   | 1.38       |
| `loop_gen3_w48` | 48/96/192 | 6          | 0.5559 | 0.1527 | 0.0806 | 0.0472      | 0.7086   | 1.63       |

- Wide minus narrow: -0.0003 on CE + who, a tenth of the 0.003 seed spread, so the speed step and the arena didn't
  run. The wide one's validation fell every epoch (CE 0.6532 to 0.5559): no overfitting, and no gain either.

## Gate 2 at the app's search length, `loop_gen3` (2026-11-23)

`python -m benchmarks.run gate2app --long`: report `benchmarks/results/2026-11-23_1309.md`, battles in
`benchmarks/results/arena/2026-11-23_1309.json`. The same 900 scenarios, seeds and 10 s as `who_all`'s run
(2026-11-21), 8 pinned workers, 5.9 hours. Background load at the start 12%.

Network minus rollouts, paired. Pass: the 95% CI of the value is above 0.

| Split    | Value          | Wins           | Death cost     | Gate 2 |
| -------- | -------------- | -------------- | -------------- | ------ |
| Roark    | -0.006 ± 0.066 | -0.050 ± 0.065 | -0.044 ± 0.042 | fail   |
| Gardenia | +0.027 ± 0.095 | -0.020 ± 0.104 | -0.047 ± 0.048 | fail   |
| Fantina  | +0.070 ± 0.096 | -0.020 ± 0.096 | -0.090 ± 0.060 | fail   |
| Maylene  | +0.023 ± 0.091 | -0.050 ± 0.094 | -0.073 ± 0.060 | fail   |
| Wake     | +0.025 ± 0.092 | -0.040 ± 0.100 | -0.065 ± 0.052 | fail   |
| Byron    | +0.197 ± 0.086 | +0.070 ± 0.089 | -0.127 ± 0.054 | pass   |
| Candice  | +0.055 ± 0.096 | +0.010 ± 0.102 | -0.045 ± 0.055 | fail   |
| Volkner  | -0.018 ± 0.097 | -0.110 ± 0.096 | -0.092 ± 0.053 | fail   |
| Champion | +0.099 ± 0.098 | +0.020 ± 0.096 | -0.079 ± 0.058 | pass   |
| All      | +0.052 ± 0.031 | -0.021 ± 0.032 | -0.074 ± 0.018 | pass   |

Both runs, rollouts / network. Stalls: battles with 10+ decisions in a row that don't hurt the foe.

| Run                      | `who_all` (2026-11-21) | `loop_gen3`       |
| ------------------------ | ---------------------- | ----------------- |
| It/decision              | 149,760 / 154,212      | 146,174 / 153,577 |
| Value                    | 0.606 / 0.672          | 0.613 / 0.665     |
| Wins                     | 76.3% / 78.7%          | 78.3% / 76.2%     |
| Deaths/win               | 0.85 / 0.62            | 0.90 / 0.58       |
| Worth lost/win           | 55 / 32                | 63 / 29           |
| Clean wins               | 34.2% / 45.4%          | 35.1% / 46.2%     |
| Decisions per battle     | 10.5 / 15.1            | 10.5 / 13.0       |
| Stop rule, of decisions  | 34.9% / 23.7%          | 34.6% / 27.1%     |
| Search hours             | 20.0 / 32.1            | 20.0 / 26.8       |
| Stalls                   | not saved              | 2.0% / 6.6%       |

- It passes overall, +0.052 ± 0.031. The gain is all death cost (-0.074 ± 0.018, below 0 in every split: deaths
  per win 0.90 to 0.58, clean wins 35% to 46%). Wins are -2.1 ± 3.2 points, level within noise.
- Per split 2 of 9 pass alone and 7 of 9 are above 0, with a CI of ±0.07-0.10. The splits differ beyond noise
  (Cochran's Q 17.8 on 8 df, p 0.02), most of it Byron. Volkner's wins are 11 points lower, its CI just below 0:
  one split in nine reaching that by chance isn't rare, but it's the one to look at first in a later run.
- It doesn't show `loop_gen3` ahead of `who_all` at 10 s: the networks' values differ by -0.007 ± 0.037 (unpaired,
  `who_all`'s battles are gone from `results/arena/`), the gaps over rollouts by -0.015 ± 0.042. The rollout
  arm played the same scenarios in both runs and moved +0.007 in value and +2.0 points of wins, since clocks
  don't repeat battles. The loop's gain at 2,500 iterations is about +0.02, below what 900 battles can see.
- What did change is how it plays: 13.0 decisions against `who_all`'s 15.1, and 17% less search time. The 59
  stalled battles still lose (61% won, rollouts 81% of the same scenarios), the other 841 are +0.058 ± 0.031.

## Step 10, before building (2026-11-23)

Scratch measurements (not in the repo). 480 random held-out decisions of `loop_gen3`'s data, leaves by `loop_gen3`.
References: the mean of 2 searches of 40,000 iterations at `TREE_C` 0.3 (ref 0.3) and at 0.1 (ref 0.1). Value lost:
the reference's best value minus its value for the action picked.

How decisive the stored searches are (31,297 rows of `loop_gen3`, 1,000 iterations, `ROOT_C` 1.2):

- The best action has 24% of the visits, an even split over the 6.0 valid actions would be 17%, and the entropy
  is 98% of an even split's. The two best actions' shares are 0.4 points apart (median).
- The most visited action is also the best by `q` in 83% of rows. The best two `q` are less than 0.005 apart in 54%.

Who finds the reference's best action (the 243 states whose actions differ by more than 0.02, ref 0.3):

| Pick by                     | Top-1 | Value lost    |
| --------------------------- | ----- | ------------- |
| Random                      | -     | 0.122 ± 0.015 |
| One-move look, 8 samples    | 49%   | 0.035 ± 0.008 |
| Stored `q` or visits, 1,000 | 60%   | 0.025 ± 0.008 |
| Fresh search, 2,500         | 73%   | 0.013 ± 0.006 |

The tree (`TREE_C` 0.3): at 2,500 iterations the mean leaf is 3.4 decisions deep, at 40,000 4.7. Nodes with 100-300
visits give their best action 27% (an even split: 21%). Effective actions per node about 5 of 5.7, effective chance
outcomes per action about 2.5.

Value saved per decision against today's search, 2,500 iterations, all 480 states, 2 runs per state, paired. Today's
loses 0.0064 (ref 0.3) and 0.0096 (ref 0.1). PUCT is below the root only and stops at a new node. The stand-in
prior is a softmax of the one-move look (one sample, temperature 0.05), its cost not counted.

| Arm                         | Ref 0.3          | Ref 0.1          | Leaf depth |
| --------------------------- | ---------------- | ---------------- | ---------- |
| `TREE_C` 0.1                | +0.0001 ± 0.0023 | +0.0022 ± 0.0021 | 3.5        |
| `TREE_C` 0.05               | -0.0001 ± 0.0020 | +0.0013 ± 0.0020 | 3.6        |
| `TREE_C` 0.02               | -0.0004 ± 0.0024 | +0.0022 ± 0.0024 | 3.7        |
| `ROOT_C` 0.5                | -0.0015 ± 0.0013 | -0.0009 ± 0.0016 | 3.4        |
| UCB, stops at a new node    | -0.0009 ± 0.0011 | -0.0007 ± 0.0015 | 3.2        |
| PUCT, even prior, c 0.3     | +0.0009 ± 0.0023 | +0.0030 ± 0.0023 | 3.4        |
| PUCT, stand-in prior, c 0.3 | -0.0011 ± 0.0032 | +0.0022 ± 0.0027 | 3.6        |

Where the loss is, both references together (442 turn decisions, 208 in play: best value 0.05-0.95, 151 where the
best kind of action, attack, status move or switch, is 0.02 or more ahead of the next kind):

- Those 151 are 31% of the states and 85% of what today's search loses at 2,500 iterations. In play is 43% and 93%.
- On them, the wrong kind picked and the value lost, by the kind that is best:

| Pick by                      | All 151    | Attack (85) | Status (22) | Switch (44) |
| ---------------------------- | ---------- | ----------- | ----------- | ----------- |
| One-move look                | 34%, 0.046 | 27%, 0.039  | 55%, 0.063  | 36%, 0.052  |
| Stored `q`, 1,000            | 19%, 0.033 | 7%, 0.015   | 23%, 0.034  | 41%, 0.065  |
| Search 2,500, today          | 14%, 0.020 | 8%, 0.013   | 11%, 0.014  | 27%, 0.036  |
| Search 2,500, `TREE_C` 0.1   | 15%, 0.016 | 10%, 0.015  | 5%, 0.003   | 30%, 0.024  |
| Search 2,500, PUCT even 0.3  | 12%, 0.014 | 9%, 0.014   | 5%, 0.002   | 22%, 0.020  |

- PUCT with an even prior saves +0.0059 ± 0.0070 on the 151, `TREE_C` 0.1 +0.0038 ± 0.0063: not separated from 0.
- Stored rows (63,013 of `loop_gen1` to `loop_gen3`, by `q` at 1,000): 38% lost (best below 0.05), 4% won, 51% in
  play, 42% in play with actions 0.05+ apart, 30% where the best kind is 0.02+ ahead (attack 17.6%, status 6.6%,
  switch 5.7%), 23% in play with a status move or switch best.

## Step 10a: the decision set and its first scores (2026-11-23)

`.nn_data/decisions/hard.npz`, 4,723 candidates examined (one turn decision per held-out battle of `loop_gen1` to
`loop_gen3`), about 70 minutes: 1,050 hard positions (350 for each kind of best action) and 450 obvious ones. Of the
candidates, 29% are out (best value below 0.05 or above 0.95), 26% obvious, 35% hard (attack 14%, switch 13%,
status 7%), 7% unclear (the two `TREE_C` references disagree) and 3% flat. By split: 143 to 218 each.
Scores are at 2,500 iterations, 2 searches per position, `python -m NeuralNetwork.make_decisions score`.

| Pick by       | Hard attack | Hard status | Hard switch | Hard, all    | Obvious      |
| ------------- | ----------- | ----------- | ----------- | ------------ | ------------ |
| One-move look | 0.099, 78%  | 0.064, 52%  | 0.063, 47%  | 0.075, 59%   | 0.0015, 0%   |
| Today         | 0.022, 23%  | 0.021, 20%  | 0.036, 32%  | 0.0264, 25%  | 0.0049, 6%   |
| `TREE_C` 0.1  | 0.014, 19%  | 0.014, 14%  | 0.019, 21%  | 0.0158, 18%  | 0.0038, 4%   |
| `TREE_C` 0.05 | 0.016, 20%  | 0.011, 12%  | 0.018, 18%  | 0.0152, 17%  | 0.0050, 5%   |

The one-move look's own numbers look worse than they are on the hard columns: the set was chosen partly by where it
fails.

The same picks scored against each half of the reference, value saved against today (0.3) on the hard positions,
paired. The set's reference is the mean of both `TREE_C`, so its tilt is about the size of what it measures at 10,000:

| Arm, iterations       | Both refs        | Ref 0.3 only     | Ref 0.1 only     |
| --------------------- | ---------------- | ---------------- | ---------------- |
| `TREE_C` 0.1, 2,500   | +0.0107 ± 0.0031 | +0.0094 ± 0.0034 | +0.0119 ± 0.0032 |
| `TREE_C` 0.05, 2,500  | +0.0113 ± 0.0034 | +0.0085 ± 0.0037 | +0.0140 ± 0.0035 |
| `TREE_C` 0.1, 10,000  | +0.0024 ± 0.0023 | -0.0017 ± 0.0027 | +0.0064 ± 0.0027 |
| `TREE_C` 0.05, 10,000 | -0.0002 ± 0.0026 | -0.0058 ± 0.0032 | +0.0055 ± 0.0031 |

- At 2,500 iterations a lower `TREE_C` is better whichever half judges it, so that isn't the reference's doing.
- At 10,000 it isn't settled: each half favours its own `TREE_C`. By both, 0.1 gains 0.0024 and has fewer mistakes
  (9% against 14%), 0.05 gains nothing. Today's own loss on the hard positions falls from 0.0264 to 0.0116, so more
  iterations fix most of what a lower `TREE_C` fixes at 2,500. The app searches about 150,000 iterations in 10 s,
  well past this table and past the 40,000 of the references.
- The 480 random positions above showed no gain at 2,500 by ref 0.3 (+0.0001) and +0.0022 ± 0.0021 by ref 0.1. The
  hard positions hold most of the loss, so a set of only those measures it better.
- The references use the same network and the same UCB search, so they're self-consistent, not the truth.
- Exploration: big mistakes (0.10 or more lost) on the hard positions, ref 0.3. At 2,500 today 10.0%, `TREE_C` 0.1
  5.9%, 0.05 6.6%. At 10,000 3.7%, 4.1% and 5.8%: 0.1 is about level and 0.05 worse. The same action in both
  searches of a position (10,000): 89%, 84%, 80%, so a lower `TREE_C` leans more on early luck.

## Step 10b: PUCT without a policy on the decision set (2026-11-23)

PUCT below the root with an even prior (`PUCT_C`, 0 = off), on the 1,050 hard positions, 2 searches per position, paired.
References as in Step 10a: UCB searches, so PUCT has no half of its own. Each cell: value saved against today
(`TREE_C` 0.3) with both references, then against the 0.3 half only.

| Arm          | 2,500, both      | 2,500, ref 0.3   | 10,000, both     | 10,000, ref 0.3  |
| ------------ | ---------------- | ---------------- | ---------------- | ---------------- |
| `TREE_C` 0.1 | +0.0107 ± 0.0031 | +0.0094 ± 0.0034 | +0.0024 ± 0.0023 | -0.0017 ± 0.0027 |
| PUCT 0.3     | +0.0105 ± 0.0032 | +0.0082 ± 0.0035 | +0.0015 ± 0.0024 | -0.0041 ± 0.0030 |
| PUCT 0.6     | +0.0086 ± 0.0029 | +0.0075 ± 0.0031 | +0.0023 ± 0.0021 | -0.0014 ± 0.0027 |
| PUCT 1       | +0.0045 ± 0.0026 | +0.0045 ± 0.0029 | +0.0022 ± 0.0016 | -0.0001 ± 0.0019 |
| PUCT 2       | -0.0024 ± 0.0021 | -0.0025 ± 0.0022 | -0.0051 ± 0.0021 | -0.0061 ± 0.0024 |

Mistakes (0.02 or more lost) and big mistakes (0.10 or more) at both references, the share of positions where both
searches pick the same, and how widely a node below the root (100+ visits) spreads, in effective actions:

| Arm          | Mistakes 2,500 / 10,000 | Big 2,500 / 10,000 | Same pick, 10,000 | Effective actions, 2,500 / 10,000 |
| ------------ | ----------------------- | ------------------ | ----------------- | --------------------------------- |
| Today        | 25.0% / 13.6%           | 9.2% / 3.9%        | 89%               | 5.2 / 4.7                         |
| `TREE_C` 0.1 | 18.0% / 9.5%            | 4.9% / 3.0%        | 84%               | 3.6 / 3.2                         |
| PUCT 0.3     | 17.2% / 10.0%           | 5.0% / 3.2%        | 84%               | 3.1 / 2.9                         |
| PUCT 0.6     | 19.8% / 10.0%           | 5.7% / 3.0%        | 86%               | -                                 |
| PUCT 1       | 22.6% / 11.9%           | 7.6% / 2.4%        | 88%               | 4.8 / 4.4                         |
| PUCT 2       | 27.9% / 18.4%           | 10.7% / 5.3%       | 91%               | -                                 |

- PUCT with an even prior is about as good as a lower `TREE_C`, not better. Its best `c` trades short searches for spread:
  0.3 gains the most at 2,500 and leans on early luck like `TREE_C` 0.1, 1 keeps today's spread and gains less.
- By the 0.3 reference at 10,000 PUCT 1 is level with today, 0.1 and 0.6 are slightly behind within the noise, and PUCT
  0.3 (-0.0041 ± 0.0030) and 2 are clearly behind. At 2,500 PUCT 1 saves the same against both halves (+0.0045).
- At 10,000 the hard attack positions lose a little with most arms, clearly only with PUCT 0.3 and 2 (-0.0045 ± 0.0040
  and -0.0033 ± 0.0026). The status ones gain about 0.004 with every arm but PUCT 2.
- Every arm but PUCT 2 gains more by the 0.1 half (+0.0044 to +0.0071) than by the 0.3 half (-0.0041 to -0.0001) at
  10,000, as with `TREE_C`: the reference's tilt.
- Speed: PUCT runs as many iterations per second as UCB (18,600-20,400) and makes 0.72-0.95 nodes per iteration against
  1.04-1.15, so equal iterations is equal time and a tree takes less memory.

## Step 10b: the arena and the app's search length (2026-11-24)

**Arena**, the 13,500 scenarios, 2,500 iterations per decision, paired against `loop_gen3` (win 75.1%, value 0.628, 1.20
deaths, stalled 7.7%). About 50 minutes per arm:

| Arm      | Value           | Wins, points | Deaths         | Decisions    | Stalled, points |
| -------- | --------------- | ------------ | -------------- | ------------ | --------------- |
| PUCT 1   | +0.012 ± 0.008  | +0.1 ± 0.8   | -0.06 ± 0.03   | -0.8 ± 0.2   | -1.1 ± 0.5      |
| PUCT 0.6 | +0.019 ± 0.008  | +0.9 ± 0.8   | -0.09 ± 0.02   | -1.0 ± 0.2   | -1.8 ± 0.5      |

PUCT 0.6 over PUCT 1: +0.007 ± 0.008. `TREE_C` 0.1 wasn't played.

**The app's length**, 360 positions of the decision set (100 hard ones per kind, 60 obvious), 150,000 iterations (10 s in
the app), 2 searches per arm. References: one search of 400,000 each of UCB 0.3, UCB 0.1 and PUCT 1 (the stop rule ends
40% of them early, 310,000 on average). Value saved against today on the 300 hard positions, by which reference judges:

| Arm          | Both UCB         | All three        | UCB 0.3          | UCB 0.1          | PUCT 1           |
| ------------ | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| `TREE_C` 0.1 | -0.0055 ± 0.0043 | -0.0068 ± 0.0043 | -0.0138 ± 0.0068 | +0.0028 ± 0.0052 | -0.0094 ± 0.0061 |
| PUCT 0.6     | -0.0049 ± 0.0050 | -0.0044 ± 0.0045 | -0.0088 ± 0.0071 | -0.0011 ± 0.0059 | -0.0033 ± 0.0058 |
| PUCT 1       | -0.0008 ± 0.0035 | +0.0004 ± 0.0029 | -0.0022 ± 0.0050 | +0.0005 ± 0.0042 | +0.0030 ± 0.0038 |

| Arm          | Mistakes, all three | Big mistakes, all three | Big mistakes, both UCB | Same pick |
| ------------ | ------------------- | ----------------------- | ---------------------- | --------- |
| Today        | 8.2%                | 2.2%                    | 3.0%                   | 91%       |
| `TREE_C` 0.1 | 11.5%               | 4.8%                    | 5.7%                   | 87%       |
| PUCT 0.6     | 9.3%                | 3.3%                    | 4.2%                   | 89%       |
| PUCT 1       | 6.5%                | 1.5%                    | 2.8%                   | 93%       |

- The order turns round with the length. At 2,500 iterations narrow searches win (0.6 and `TREE_C` 0.1), at 150,000 they
  lose about 0.005 and make more big mistakes. `TREE_C` 0.1 isn't clearly better even by its own reference.
- At 150,000 PUCT 1 is level with today and better than `TREE_C` 0.1 (+0.0046 ± 0.0039 by both UCB) and PUCT 0.6
  (+0.0041 ± 0.0034). Fewer mistakes by all three references counts its own one, by both UCB it's level.
- The lower `TREE_C` loses the most on switches (big mistakes 5.5% against 1.0%, all three).
- At 150,000 on the obvious ones no arm differs from today within the noise (PUCT 0.6: -0.005 ± 0.008, 3.3% big mistakes).
- The references are 2.7 times as long as the arms and share the network, so they say where more search leads, not what's
  right. They pick the same action 81% (UCB 0.3 and 0.1) to 89% (UCB 0.3 and PUCT 1) of the time.

## Step 10c: policy experiments (2026-11-24)

Prototypes outside the repo, to choose the head before building it. The policy scores `ACTION_ORDER`'s slots: moves from
[move encoding, context], switches from [that Pokemon's encoding, context], one hidden layer of 32, context = the foe's
active, the network's hidden layer. Target: softmax of the action values over 0.05.

**The policy's own pick** on 27,000 held-out positions of `policy_10k` (the one-move look on 6,000 of them), scored by the
10,000-iteration search that made them. Value lost, mistakes (0.02 or more), big mistakes (0.10 or more), and value lost
where the best action is an attack, a status move or a switch:

| Pick                                            | Lost   | Mistakes | Big   | Attack | Status | Switch |
| ----------------------------------------------- | ------ | -------- | ----- | ------ | ------ | ------ |
| Random                                          | 0.1183 | 66.4%    | 36.3% | 0.1268 | 0.0842 | 0.1192 |
| Stored `q`, 1,000 iterations                    | 0.0150 | 14.3%    | 4.7%  | 0.0116 | 0.0129 | 0.0258 |
| One-move look                                   | 0.0317 | 28.2%    | 10.1% | 0.0278 | 0.0323 | 0.0416 |
| Frozen `loop_gen3`, no foe active in the context | 0.0419 | 32.7%    | 13.1% | 0.0249 | 0.0571 | 0.0776 |
| Frozen                                          | 0.0388 | 31.2%    | 12.3% | 0.0244 | 0.0511 | 0.0694 |
| Frozen, foe damage inputs                       | 0.0349 | 29.1%    | 10.9% | 0.0227 | 0.0496 | 0.0576 |
| Frozen, foe damage, 4.6M stored rows first      | 0.0347 | 28.6%    | 10.8% | 0.0223 | 0.0500 | 0.0577 |
| Whole network                                   | 0.0356 | 29.2%    | 11.3% | 0.0225 | 0.0481 | 0.0623 |
| Whole network, 4.6M stored rows first           | 0.0334 | 27.4%    | 10.5% | 0.0215 | 0.0422 | 0.0597 |
| Whole network, foe damage                       | 0.0322 | 27.6%    | 10.0% | 0.0216 | 0.0436 | 0.0529 |
| Whole network, foe damage, 4.6M rows first      | 0.0305 | 25.8%    | 9.5%  | 0.0200 | 0.0412 | 0.0516 |

- The rows were trained at different times, on 252,000 to 303,000 positions, so differences of about 0.001 mean nothing.
- Frozen fails the check: worse than the one-move look, and it stops improving (10%, 30% and all of 252,000 positions:
  0.0419, 0.0401, 0.0388). The whole network keeps improving with data (with the foe damage, half of 303,000 positions
  0.0342, all 0.0322), but it isn't `loop_gen3`'s values any more.
- **The encoder doesn't have what the foe's active does to my bench.** "Foe damage" adds 13 numbers per Pokemon of mine: the
  foe's best, second and mean damage into it, whether and how many of its moves KO, its own best damage and KO against the
  foe, speed and HP. With the network frozen it gains 0.0043, more than 10 times the data does (0.0031). The trainer AI's pick on top: 0.0342
  (one pick), 0.0334 (eight), at 12 µs a state with the damage table: not used.
- Hidden width 128: 0.0336 frozen with foe damage. `T` 0.01, 0.02 and 0.1: within 0.0007 of 0.05. Three layers of
  128 are no better (0.0401 without the foe damage). Training on
  the expected value lost instead of the softmax is better at attacks (0.0188) and worse at the rest (0.0408 overall).
- Only the last row is better than the one-move look overall. It's still worse at status moves and switches.

**In the search**, PUCT below the root with the policy as prior, 1 in 4 of the prior spread evenly (`eps`), `c` 1, at equal
iterations. `loop_gen3`'s values for "frozen", a second network for "whole" (its 2x cost isn't counted). Value lost on the
1,050 hard positions, both references, 2 runs at 2,500 and 1 at 10,000, with the saving against PUCT 1 paired:

| Arm                         | 2,500  | Saved over PUCT 1 | Big   | 10,000 | Saved over PUCT 1 | Big  |
| --------------------------- | ------ | ----------------- | ----- | ------ | ----------------- | ---- |
| Today                       | 0.0264 | -0.0045 ± 0.0026  | 9.2%  | 0.0119 | -0.0028 ± 0.0022  | 4.2% |
| PUCT 1                      | 0.0220 |                   | 7.6%  | 0.0092 |                   | 2.5% |
| Frozen, foe damage, `c` 1   | 0.0162 | +0.0057 ± 0.0029  | 4.7%  | 0.0102 | -0.0010 ± 0.0028  | 2.8% |
| Frozen, foe damage, `c` 2   | 0.0200 | +0.0020 ± 0.0023  | 6.3%  | 0.0129 | -0.0037 ± 0.0027  | 3.7% |
| Whole, foe damage, `c` 1    | 0.0156 | +0.0064 ± 0.0027  | 5.0%  |        |                   |      |
| The same, `eps` 0.1         | 0.0147 | +0.0072 ± 0.0029  | 4.4%  | 0.0123 | -0.0032 ± 0.0029  | 3.8% |
| Whole, foe damage, `c` 2    | 0.0180 | +0.0039 ± 0.0024  | 5.6%  | 0.0121 | -0.0029 ± 0.0027  | 3.4% |
| Frozen, fading, `N0` 30     |        |                   |       | 0.0111 | -0.0019 ± 0.0027  | 3.4% |
| Frozen, fading, `N0` 100    |        |                   |       | 0.0109 | -0.0018 ± 0.0028  | 3.3% |
| Whole, fading, `N0` 30      |        |                   |       | 0.0113 | -0.0021 ± 0.0028  | 3.1% |
| Whole, fading, `N0` 100     |        |                   |       | 0.0106 | -0.0014 ± 0.0026  | 2.9% |
| The same, `c` 2             |        |                   |       | 0.0144 | -0.0053 ± 0.0029  | 4.3% |

Fading: the policy's share of the prior is `N0` / (`N0` + the node's visits), the rest even. The frozen rows use the head
"Frozen, foe damage, 4.6M stored rows first" above.

**Arena**, every third of the 13,500 scenarios (4,500), 2,500 iterations, frozen with foe damage, `c` 1:

| Arm      | Wins  | Value | Deaths | Stalled |
| -------- | ----- | ----- | ------ | ------- |
| Today    | 76.2% | 0.638 | 1.164  | 8.0%    |
| PUCT 1   | 75.9% | 0.647 | 1.106  | 6.5%    |
| PUCT 0.6 | 75.5% | 0.647 | 1.100  | 5.8%    |
| Policy   | 77.5% | 0.666 | 1.016  | 5.2%    |

Policy minus today +0.0281 ± 0.0129 value, minus PUCT 1 +0.0195 ± 0.0128 (wins +1.62 ± 1.34 points). Equal iterations, not
equal time.

**The app's length**, the 300 hard positions of Step 10b's check, same references, 2 runs. Saved against today:

| Arm                      | Lost, all three | All three        | Both UCB         | UCB 0.3          | UCB 0.1          | Big, all three |
| ------------------------ | --------------- | ---------------- | ---------------- | ---------------- | ---------------- | -------------- |
| PUCT 1                   | 0.0058          | +0.0004 ± 0.0029 | -0.0008 ± 0.0035 | -0.0022 ± 0.0050 | +0.0005 ± 0.0042 | 1.5%           |
| Frozen, `c` 1            | 0.0140          | -0.0077 ± 0.0056 | -0.0075 ± 0.0054 | -0.0138 ± 0.0081 | -0.0011 ± 0.0062 | 5.2%           |
| Frozen, fading, `N0` 100 | 0.0127          | -0.0064 ± 0.0048 | -0.0078 ± 0.0049 | -0.0155 ± 0.0071 | -0.0002 ± 0.0062 | 4.3%           |

- The policy makes short searches better (in the arena too), gains nothing at 10,000 and by these references is behind today
  at 150,000, the most on switches (0.0186 against 0.0040). It behaves like the narrow searches of Step 10b.
- The references are searches of the same network, and a wide one favours wide arms, so whether the policy plays worse at
  150,000 was checked by playing the disputed positions out (next section): it isn't confirmed.
- Cost: the head with the foe damage takes 8 µs in njit (the damage 3-4) beside 41 µs for a leaf, on a busy PC: about 20%, over
  the 15% of 10c's check. In the prototype the search ran 18% fewer iterations a second.
- A node can be reached that has no priors: a 10,000 run stopped on one. The cause isn't known (a guess: two states share a
  `node_key`, one of them over; 125 more searches of 10,000 never hit one). Whatever is built needs an even prior there.
- The first scores of every policy arm were plain UCB's: the prototype's policy was silently off under one file name, the
  cause not found (a stale compiled copy is a guess). Every run above printed how often its picks differ from the first arm's.

## Step 10c: the disputed positions played out (2026-11-24)

No reference search judges here. From a position, each action is played and the battle finished by today's search at 1,500
iterations, the same seeds for every action of a position. The value is `evaluate_terminal`'s.

**Control: can it see what the references see?** The 198 hard positions of Step 10b's check where all 12 searches of 150,000
pick the same action and it isn't the tempting one. That pick against the tempting pick, 32 battles each (12,672):

| References (mean of three) predict | Positions | Predicted | Played           |
| ---------------------------------- | --------- | --------- | ---------------- |
| under 0.02                         | 12        | +0.007    | -0.024 ± 0.049   |
| 0.02 to 0.05                       | 20        | +0.038    | +0.001 ± 0.021   |
| 0.05 to 0.10                       | 35        | +0.072    | +0.058 ± 0.024   |
| 0.10 to 0.20                       | 71        | +0.148    | +0.068 ± 0.025   |
| 0.20 and more                      | 60        | +0.339    | +0.220 ± 0.040   |
| all                                | 198       | +0.173    | +0.100 ± 0.020   |

The pick is better on 79%, correlation +0.71, slope 0.64 (each reference alone 0.69-0.72 and 0.60-0.66). So the play-outs work,
and the references are right about clear gaps and overstate them. Gaps under 0.05 aren't confirmed, though 32 positions can't
say much.

**The disputed ones:** the 102 of 300 hard positions where the 12 searches (six arms, two each) don't all agree, 250 actions,
64 battles each (16,000). Minus today's picks, what each reference predicts on these positions and what was played:

| Arm                      | UCB 0.3 | UCB 0.1 | PUCT 1  | All three | Played           |
| ------------------------ | ------- | ------- | ------- | --------- | ---------------- |
| PUCT 1                   | -0.0065 | +0.0016 | +0.0088 | +0.0013   | +0.0032 ± 0.0049 |
| `TREE_C` 0.1             | -0.0405 | +0.0083 | -0.0276 | -0.0199   | +0.0026 ± 0.0068 |
| PUCT 0.6                 | -0.0258 | -0.0033 | -0.0098 | -0.0130   | +0.0050 ± 0.0068 |
| Policy, frozen, `c` 1    | -0.0407 | -0.0033 | -0.0243 | -0.0228   | +0.0089 ± 0.0110 |
| Policy, fading, `N0` 100 | -0.0455 | -0.0005 | -0.0109 | -0.0190   | +0.0098 ± 0.0106 |

- **The losses the references gave `TREE_C` 0.1, PUCT 0.6 and the policy at 150,000 aren't there when the positions are played
  out.** The predicted -0.013 to -0.023 (all three) are outside every interval, and no arm is separated from today. So Step
  10b's "narrow searches lose at 150,000" isn't confirmed, and neither is "the policy is behind at 150,000".
- Between the played actions of a disputed position the references don't predict the play-outs: correlation -0.07 to -0.17
  (halves of the play-outs against each other +0.41). Each reference's favourite is worth the same as today's pick (-0.0016
  to +0.0026, all within noise).
- What this doesn't show: the battles are finished by a short search, so a line that only pays with a strong follow-up
  counts for less than it's worth to a 10 s search. It isn't a proof that the arms are equal at the app's length.
- The small gaps of the decision set (a mistake is 0.02 or more) are within the references' error at this length, the big
  ones (0.10 or more) aren't.

## Step 10d: Gate 4, the policy in the search (2026-11-25)

`loop_gen3_policy` (the values are `loop_gen3`'s bit for bit), PUCT 1 below the root, 1 in 4 of the prior spread evenly
(`even` 0.25). Value kernels of 2026-11-24, 8 processes. The arms are interleaved, the same scenarios and seeds for each.

**0.1 s per decision**, all 13,500 arena scenarios:

| Arm    | Wins  | Value  | Deaths | Stalled | Decisions | Iterations per decision |
| ------ | ----- | ------ | ------ | ------- | --------- | ----------------------- |
| Today  | 74.8% | 0.6257 | 1.210  | 7.3%    | 14.6      | 2,985                   |
| PUCT 1 | 75.7% | 0.6430 | 1.134  | 6.4%    | 14.0      | 3,020                   |
| Policy | 76.9% | 0.6643 | 1.034  | 5.1%    | 12.8      | 2,790                   |

| Difference          | Value            | Wins, points | Deaths         |
| ------------------- | ---------------- | ------------ | -------------- |
| Policy minus PUCT 1 | +0.0213 ± 0.0076 | +1.18 ± 0.79 | -0.100 ± 0.024 |
| Policy minus today  | +0.0386 ± 0.0076 | +2.07 ± 0.80 | -0.176 ± 0.025 |
| PUCT 1 minus today  | +0.0173 ± 0.0076 | +0.89 ± 0.81 | -0.075 ± 0.025 |

By scenario group, policy minus PUCT 1: ahead in 15 of 18, the other three (the early contested set, Fantina and Volkner
contested, 300 scenarios each) within noise.

**12,500 iterations per decision**, every third scenario (4,500). Today's battles are from 2026-11-24, with the kernels before
the speed-up:

| Arm    | Wins  | Value  | Deaths | Stalled | Decisions | Iterations a second |
| ------ | ----- | ------ | ------ | ------- | --------- | ------------------- |
| Today  | 77.2% | 0.6547 | 1.069  | 7.0%    |           |                     |
| PUCT 1 | 78.3% | 0.6721 | 1.006  | 6.2%    | 13.3      | 23,292              |
| Policy | 78.1% | 0.6782 | 0.964  | 5.3%    | 12.5      | 20,727              |

| Difference                              | Value            | Wins, points | Deaths         |
| --------------------------------------- | ---------------- | ------------ | -------------- |
| Policy minus PUCT 1                     | +0.0062 ± 0.0126 | -0.18 ± 1.30 | -0.042 ± 0.040 |
| Policy minus today                      | +0.0235 ± 0.0128 | +0.89 ± 1.33 | -0.105 ± 0.041 |
| PUCT 1 minus today                      | +0.0174 ± 0.0127 | +1.07 ± 1.30 | -0.062 ± 0.041 |
| Policy at 0.1 s minus PUCT 1 at 12,500  | -0.0036 ± 0.0128 | -1.13 ± 1.33 | +0.009 ± 0.041 |
| Policy at 0.1 s minus today at 12,500   | +0.0138 ± 0.0129 | -0.07 ± 1.33 | -0.054 ± 0.042 |
| Policy at 12,500 minus policy at 0.1 s  | +0.0097 ± 0.0129 | +0.96 ± 1.34 | -0.051 ± 0.041 |
| PUCT 1 at 12,500 minus PUCT 1 at 0.1 s  | +0.0298 ± 0.0130 | +2.91 ± 1.37 | -0.119 ± 0.041 |

Search time a fight, same 4,500: policy at 0.1 s 1.27 s, PUCT 1 at 12,500 7.02 s, policy at 12,500 7.37 s.

**Decision set**, 2,500 iterations, value lost (`.nn_data/decisions/hard_scores.md`, 2026-11-24 22:22):

| Arm    | Attack | Status | Switch | Hard   | Obvious | Big mistakes, hard |
| ------ | ------ | ------ | ------ | ------ | ------- | ------------------ |
| Today  | 0.0215 | 0.0211 | 0.0369 | 0.0265 | 0.0048  | 9.5%               |
| PUCT 1 | 0.0205 | 0.0190 | 0.0274 | 0.0223 | 0.0044  | 7.9%               |
| Policy | 0.0174 | 0.0117 | 0.0175 | 0.0155 | 0.0034  | 4.5%               |

Policy minus PUCT 1, saved on the hard ones: +0.0068 ± 0.0027.

- **Gate 4 passes:** the 0.1 s interval is above 0, no kind of the decision set is worse, and at 12,500 the policy isn't behind
  PUCT 1. At 12,500 its lead is inside the noise (4,500 battles see about 0.013), so the gain shrinks as the search gets longer.
- Deaths are the part that still shows at 12,500 (-0.042 ± 0.040), and it wins the same number of fights.
- Not measured: full battles at the app's search length (it runs until the main path is settled, often 100,000 and more).
  Step 10c's reference searches and play-outs at 150,000 disagree with each other there.

## When a search has settled (2026-11-25)

The app's search (`loop_gen3_policy`, PUCT 1, `even` 0.25, pruned every 2,500), recorded to 300,000 iterations without
stopping, 2 runs per decision (the benchmark fights 4 runs, to 600,000). Set 1 is the 22 benchmark fights, 60 arena starts
and 89 mid-battle decisions (171 decisions, 386 runs), the rules were chosen on it. Set 2 is 210 new decisions, 420 runs.
Two 300,000 runs of a decision pick the same move in 93% and 90%.

A pick is the most visited move. "Flat N": the same pick, and its value moved by at most 0.01, over the last N iterations.
"Leader N": the same plus 70% of the visits. Every rule also includes the app's own (30,000 visits on a finished path).
Cut at 300,000. Numbers are set 1 | set 2. "Cost": stops whose pick is worth 0.02 or more less than the one at 300,000.

| Rule                            | Fired     | Mean iterations | Mean time       | Cost          | Win % off, mean |
| ------------------------------- | --------- | --------------- | --------------- | ------------- | --------------- |
| The app's own                   | 27%, 34%  | 258k, 244k      | 16.3 s, 14.6 s  |               |                 |
| Leader 25,000 or flat 100,000   | 96%, 98%  | 111k, 96k       | 6.9 s, 5.5 s    | 0.0%, 0.5%    | 1.0, 0.9 points |
| Leader 50,000 or flat 100,000   | 96%, 97%  | 134k, 121k      | 8.6 s, 7.1 s    | 0.0%, 0.2%    | 0.6, 0.6 points |
| Flat 100,000 alone              | 85%, 93%  | 170k, 164k      | 11.1 s, 9.9 s   | 0.0%, 0.0%    | 0.3, 0.3 points |

- The app shows "Settled" by the third row (`SETTLED_*` in `SearchEngine/helper.py`). It was adjusted after set 2, which had
  a pre-fixed 25,000 rule and gave it one decision lost in both its runs (Extra-Candice-1112, a move that led with 80% of
  the visits until 50,000 and then lost it), so set 2's 0.2% is a bit optimistic.
- In 45 of the 368 and 29 of the 393 runs that fired, the label went off again later: that's the pick or its value moving.
- Flat 50,000 rules cost 1 to 1.9%. Roark weak's win % climbs from 10% at 25,000 to 62% at 600,000 with the same move.
- 37 low-win decisions run to 1,000,000: after the label the win % is +0.4 points on average, +6.5 at most (Extra-Fantina-554,
  8% to 14%), and one went from 3% to 7% with another move. Barry 2-P's old climb (6% until 200,000) is gone.

**Are the numbers right once they've settled?** Each decision's pick at the label, then the policy at 2,500 iterations
a decision, 16 battles per decision (381 decisions, 6,096 battles). Deaths are per win, on the 350 decisions with 3 wins or
more. Won 77.4%, 0.63 deaths.

| Read at    | Win %, shown | Minus played  | Deaths, shown | Minus played     | Win % error beyond the battles' luck |
| ---------- | ------------ | ------------- | ------------- | ---------------- | ------------------------------------ |
| 10,000     | 71.8         | -5.6 ± 1.4    | 0.85          | +0.221 ± 0.040   | 13.1 points                          |
| 25,000     | 72.4         | -5.0 ± 1.3    | 0.83          | +0.201 ± 0.038   | 12.1 points                          |
| **The label** | 73.9      | -3.4 ± 1.0    | 0.78          | +0.151 ± 0.030   | 8.1 points                           |
| 300,000    | 74.4         | -3.0 ± 1.0    | 0.77          | +0.135 ± 0.030   | 7.6 points                           |

By the win % at the label:

| Shown     | Decisions | Shown | Played | Minus played | At 300,000 |
| --------- | --------- | ----- | ------ | ------------ | ---------- |
| 0-5%      | 20        | 1.1   | 3.1    | -2.1 ± 2.6   | 1.1        |
| 5-20%     | 19        | 11.7  | 15.8   | -4.1 ± 3.7   | 12.0       |
| 20-40%    | 22        | 30.1  | 32.1   | -2.0 ± 6.2   | 30.7       |
| 40-60%    | 39        | 50.0  | 57.2   | -7.2 ± 6.0   | 50.8       |
| 60-80%    | 56        | 71.8  | 78.7   | -6.9 ± 3.5   | 72.6       |
| 80-95%    | 89        | 88.9  | 93.0   | -4.1 ± 1.8   | 89.5       |
| 95-100%   | 136       | 98.4  | 99.3   | -0.8 ± 0.4   | 98.7       |

- The search is too careful: it shows a win chance about 3 points low and about 0.15 deaths per win too many. Waiting from the
  label to 300,000, about 2.3 times the search, takes away only 0.4 points and 0.016 deaths of it. So the label isn't what's
  inaccurate, and more search doesn't fix it.
- The played battles used a weaker search (2,500 a decision) than the app's, so the real gap to the app's play could be larger.
- Not measured: the other moves on screen. In the app check the Best move had 130,000 visits and the others 80 to 160 each.
