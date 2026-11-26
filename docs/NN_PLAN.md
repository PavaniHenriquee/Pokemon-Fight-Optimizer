# Neural network

Finished on 2026-11-25: every step is done and the network runs in the app. This file is what to know from now on, above all how to retrain it. The rest is only for looking things up:

- `docs/NN_LOG.md`: what each step did and why, the old plan included. Comments in the code that cite "NN_PLAN Step 5", "NN_PLAN 8g" or "NN_PLAN 10a" mean the section with that number there.
- `docs/NN_MEASUREMENTS.md`: every benchmark table.
- What isn't done is in `KNOWN_GAPS.md`.

## What the app uses

- `NeuralNetwork/data/loop_gen3_policy.npz` (`APP_MODEL` in `backend/main.py`): the value network `loop_gen3` with a policy head on top. The head doesn't change the values.
- The battle search is PUCT below the first decision with the policy's guess per action (`APP_PUCT_C` 1, `APP_PRIOR_EVEN` 0.25), and UCB at the first decision, so every action on screen keeps its visits. Everything else (data, worth, the set table, rollouts) stays on UCB.
- Worth searches its sub-battles with the value network too (50 iterations, no policy, `NET_ITERATIONS` in `SearchEngine/worth.py`), on its own scale `D_REF_NET`. Without the network every worth stays 100.
- A network that's missing, broken or made for another layout leaves the app on rollouts. Only the backend log says so, and `test_the_shipped_network_loads` fails.

## Do I need to retrain?

| What changed | Old data | The network | What to do |
| --- | --- | --- | --- |
| A bug in something rare (one move, ability or item) | fine | loads, the log warns | Nothing |
| A new move, ability or item, no new slot | fine | loads, it's "unknown" to it | Nothing, it's learned at the next retrain |
| The numbers of `evaluate_terminal` (death cost, worth) | fine | loads | Nothing, they're applied when it runs |
| A bug in something most battles meet (damage, turn order, the trainer AI, a common item) | a little wrong | loads, the log warns | Recipe A |
| The same, and it changes how most battles go | wrong | loads, the log warns | Recipe A with only new data |
| The encoder (`NeuralNetwork/models.py`) | fine | refused | Recipe B |
| The policy's inputs (`POLICY_NAMES`) | fine | refused | Recipe B, only its second command, with `--model loop_gen3` |
| The battle layout: a new or removed slot, flag or size (`Pok`, `Move`, `Flags`, `Sec`, `Item`, `Field`, `idx_const.py`) | refused | refused | Recipe C |

- What's "rare" is a guess, not measured. The question is whether a battle the network learned from would often have gone differently.
- **Put layout changes off and make them together.** Each one costs a Recipe C.

## Retraining

On the home PC, in a terminal at the project root with the `.venv` active and `requirements-train.txt` installed. No tests or gates: the settings below are the ones that won, and they're the commands' defaults. Every data command resumes when it's run again and keeps the PC awake. The training commands don't, so turn Windows' sleep off before leaving one to run alone. The times are the PC's, yours is about 5 minutes.

Choose a `<name>` that isn't used yet. `--first-seed` has to be new for each data run: 1200000000 first, then 10000000 more each time, so no two runs share a battle.

### Recipe A: an engine fix, one night (about 8 h)

1. **The night**, 7 hours, about 3.8M states, played by the app's value network:

   ```
   python -m NeuralNetwork.make_data search --split all --model loop_gen3 --first-seed 1200000000 --name <name>
   ```

2. **The value network**, about 50 minutes (2.2 per million states):

   ```
   python -m NeuralNetwork.make_model train --data search_all_1000 loop_gen1 loop_gen2 loop_gen3 <name> --name <name>
   ```

3. **Its policy head**, under a minute. The positions in `.nn_data/policy_10k` stay good:

   ```
   python -m NeuralNetwork.make_policy train --model <name> --name <name>_policy
   ```

4. **Ship it**: the five steps under "Shipping".

To start all of it before bed (PowerShell):

```
python -m NeuralNetwork.make_data search --split all --model loop_gen3 --first-seed 1200000000 --name <name>; if ($?) { python -m NeuralNetwork.make_model train --data search_all_1000 loop_gen1 loop_gen2 loop_gen3 <name> --name <name> }; if ($?) { python -m NeuralNetwork.make_policy train --model <name> --name <name>_policy }
```

- The next time, add this run's folder to the list in 2 and use this network in 1, `--model <name>` (without `_policy`).
- **When the fix changes most battles**, the old folders teach the old engine. Run 1 for two or three nights (the same command adds to the folder) and train on `<name>` alone. 10M states of only network play were as good as 19M with the old base (-0.001 ± 0.008, with a few more stalls: 9.3% of battles against 7.7%), one night alone is too little (see "What's known").

### Recipe B: an encoder change, about 45 minutes

```
python -m NeuralNetwork.make_model train --data search_all_1000 loop_gen1 loop_gen2 loop_gen3 --name <name>
python -m NeuralNetwork.make_policy train --model <name> --name <name>_policy
```

Then ship it.

### Recipe C: a layout change, from nothing (about 25 h of PC)

Nothing old loads, so a network has to be started from rollouts again. `<base>` and `<name>` are two new names.

1. **The base**, 14 hours, about 7M states, played with rollouts. `--hours inf` runs until its window is closed:

   ```
   python -m NeuralNetwork.make_data search --split all --hours 14 --first-seed 1300000000 --name <base>
   ```

2. **A first network**, about 15 minutes:

   ```
   python -m NeuralNetwork.make_model train --data <base> --name <base>
   ```

3. **A night with it**, 7 hours:

   ```
   python -m NeuralNetwork.make_data search --split all --model <base> --first-seed 1310000000 --name <name>
   ```

4. **The value network**, about 25 minutes. This round is where the gain was, two more only tied:

   ```
   python -m NeuralNetwork.make_model train --data <base> <name> --name <name>
   ```

5. **The policy's positions**, 2 hours at about 50,000 an hour. Rename `.nn_data/decisions/hard.npz` first: the old set is refused, and `make_policy data` needs one to know which battles to skip, a tiny one will do (seconds):

   ```
   python -m NeuralNetwork.make_decisions make --model <name> --data <name> --candidates 200 --iterations 2000
   python -m NeuralNetwork.make_policy data --name <name>_positions --model <name> --runs <name> --until HH:MM
   ```

   A new `--name`, because `policy_10k` has the old layout's parts in it.

6. **The policy head**, then ship it:

   ```
   python -m NeuralNetwork.make_policy train --data <name>_positions --model <name> --name <name>_policy
   ```

### Shipping

1. Copy `.nn_data/models/<name>_policy/value.npz` to `NeuralNetwork/data/<name>_policy.npz`.
2. Set `APP_MODEL = "<name>_policy"` in `backend/main.py`. Delete the old file from `NeuralNetwork/data/`, it would ship too.
3. Measure worth's scale with it, about a minute: `python -m benchmarks.worth_net agree --arms net50-table --weights NeuralNetwork/data/<name>_policy.npz`, and set `D_REF_NET` in `SearchEngine/worth.py` to its D_REF column.
4. Run `pytest`.
5. For the installed app: `npm run dist` in `frontend/`. Bump `version` in `frontend/package.json` first.

**One optional check, 50 seconds**, when the layout hasn't changed (it needs the old `hard.npz`):

```
python -m NeuralNetwork.make_decisions score --arms model=loop_gen3 model=<name> --repeats 1
```

The "hard (1050)" column is what's lost per decision: `loop_gen3` 0.027, and a network trained badly on purpose 0.056. A new one near 0.027 is fine. Its references come from the old engine, so after a fix it only catches a broken network, not a small difference. The real test, when it's worth it, is full battles: `python -m NeuralNetwork.loop --compare <name> loop_gen3`, about 50 minutes per network not played yet.

## What's known, so it isn't tested again

- **Settings:** 32/64/128 (a bigger one didn't help on 21.6M states), 6 epochs, `lam` 1.0 (the battle's real result), everything else the defaults.
- **More data helps, slower each time:** 2.25M to 4.5M states +0.011 in value, 4.5M to 9.0M +0.022 (both ± 0.018).
- **Data from the network's own search is what helped.** One generation was +0.014 ± 0.008 over the network without it, two more were +0.005 ± 0.008. A fourth isn't worth a night.
- **Tried and lost:** newer data weighted up, dropping the rollout base (a tie), a wider network, `ROOT_C` 0.3, `TREE_C` 0.1, `c` 2 with the policy, a policy share that fades with visits, the policy's pick without a search.
- **The policy head:** positions help little (25,000 to 252,000: 0.0419 to 0.0388 lost on its own pick), what helped was giving it the foe's damage into my bench. 100,000 positions is plenty.
- **What it buys:** at 0.1 s per decision the policy is +0.0213 ± 0.0076 over PUCT without it and +0.0386 ± 0.0076 over UCB. At 0.1 s it plays as well as PUCT without it does at 12,500 iterations, in 1.3 s of search a fight against 7.0. At 12,500 both ways it isn't measurably better (+0.0062 ± 0.0126), and full battles at the app's length aren't measured.
- **The win % on screen is about 3 points low and deaths about 0.15 too many**, and more search doesn't fix that (`docs/NN_MEASUREMENTS.md`, "When a search has settled").

## Rules that still hold

- Network work changes nothing in `Engine/`, so golden snapshots must not move.
- `heuristic_prob` stays 0.48, and the search gets no hand-written preferences. The sheet's Complete version (COM lines) is the source of truth for game data.
- Labels come from search-played battles. Rollouts are only the start (Recipe C) and the fallback.
- The value head outputs 7 classes (a loss, or a win with 0 to 5 more deaths) and a who head says which of mine die, priced with worth. `value`, `win` and `dead` are computed from them when it runs, so their prices need no retraining.
- Inference is hand-written njit (`inference.py`): weights are one flat `float32` array passed as an argument, never a module global. Kernels are `@njit(fastmath=True)` and slice before the inner loop. No torch or ONNX when the app runs: torch is dev-only and stays out of `RUNTIME` in `build_python.py`.
- Move, ability and item ids go through a name vocabulary in the weights file, so a shift of ids doesn't break a network.
- `coverage.py` lists every slot and bit as encoded or ignored, and a test fails on a new one. Bump `ENCODER_VERSION` when a feature's meaning changes without its name changing.
- Data is raw `battle_array` plus the real outcome, in shards under `.nn_data/` (gitignored), refused for another layout. Encoding happens while training, so an encoder change needs no new data.
- Data runs as 8 independent single-threaded processes, each pinned to its own core. Anything the backend imports has to be in `RUNTIME`.
- Benchmarks live in `benchmarks/`, outside `NeuralNetwork/`, or they'd ship in the installer.
- Time and train on the home PC (7800X3D) only.

## Open ideas (not scheduled, your call)

- **Why the numbers are too careful:** probably the tree's average counts moves it only tried out. To measure before changing anything.
- **Reusing old data after a layout change:** a new slot only needs the old states copied by name with the new one at 0. Not built, and it would save most of Recipe C's data.
- **Flat values in hard fights:** when every leaf is near 0, exploring dominates. Scaling the values to the range seen in the tree is the usual fix, testable as an arena arm.
- **Long plans such as PP stalling:** the depth caps count a cut-off battle as a loss (`KNOWN_GAPS.md`), there's no set of positions where stalling is right, and no data that starts from them. Rollouts never stall on purpose.
