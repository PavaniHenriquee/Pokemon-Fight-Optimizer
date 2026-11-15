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
