# Nuzlocke Battle Optimizer

A desktop app that helps you play a Pokemon Nuzlocke, where a Pokemon that faints is gone for good. You give it your team and the trainer you're about to fight. It searches the battle and tells you which move or switch wins while losing the fewest Pokemon, and which ones the search would rather risk.

Under the hood it's Monte Carlo Tree Search (MCTS) over a Generation IV battle engine I wrote from scratch, guided by a small neural network trained on the search's own battles. The first target is Renegade Platinum, Drayano's harder version of Pokemon Platinum: every singles trainer, up to and including the Champion.

![Analyze: Prinplup's first turn against Roark's Nosepass. Bubble is best, and the panel shows what Nosepass's answers leave behind](docs/images/analyze.png)

## Why I built it

I wanted a project with three things at once:

- **A simulation big enough to have real edge cases.** Gen IV has hundreds of moves, abilities and items that interact, a trainer AI with its own quirks, and plenty of randomness.
- **A search problem where mistakes cost something.** In a Nuzlocke a win that loses your best Pokemon can be worse than a slower, safer one. That's a reason to value the risk of a death, not only the chance of winning.
- **Performance that matters.** Randomness means a good answer needs hundreds of thousands of simulated turns, and it has to arrive while you're sitting at the game.

Pokemon fits because I know its rules well and they're precisely defined, so the work goes into the engine and the search, not into designing a game. Most MCTS examples are deterministic games like chess or Go. This one is full of chance: damage rolls, critical hits, accuracy, and an opponent that picks moves with weighted randomness.

## What the app does

**Setup.** Build your party from your box (it imports your box straight from the game's save file), pick the trainer, and check their team, held items and bag. Each of your Pokemon gets a worth: how much its death should cost, computed from how much it helps in the fights left in the run. The Best party button picks the six to bring from your box: who leads, their held items, their levels and the level-up moves to learn, kept under the level cap before a Gym Leader. It asks before each evolution and each doubtful move, with the odds both ways.

![Setup: a Piplup run's party against Gym Leader Roark, each member with its worth](docs/images/setup.png)

**Analyze.** The search runs live. Every move and switch shows its chance of winning, the expected deaths when it wins, and how much the search looked at it. The best one is marked, and a "Settled" label says when it has stopped changing. Pick a move to see what the opponent can answer with and where each outcome leaves both sides. Picking the outcome that happened in your game starts the search again from there.

![Analyze, turn 2: Prinplup was paralyzed, and the search would switch to Luxio, whose Intimidate lowers Nosepass's Attack](docs/images/analyze_turn2.png)

**Tracker.** Your run: the first encounter on every route, what you can still catch with the items you have, the item pickups, your bag, and the dead.

![Tracker: the same run, one encounter per location, Budew dead and a Magikarp missed](docs/images/tracker.png)

## How it works

1. **Battle engine** (`Engine/`, `Models/`, `DataBase/`). Gen IV singles: 467 moves, 123 abilities and 165 items, 505 species, the 464 trainers of Renegade Platinum's 9 splits with their real teams and items. The whole battle is one flat `int32` NumPy array, and every function on it is compiled with Numba, so there's no Python object in the hot path. Mechanics are checked against the game's decompilation and Pokemon Showdown.
2. **Trainer AI** (`Models/trainer_ai.py`). The opponent picks its moves the way the real game does, including its quirks and its peeks at your hidden information, so the search plans against the opponent you'll actually face.
3. **Search** (`SearchEngine/`). Single-threaded MCTS. Each move can lead to many outcomes, merged when they leave the same state. A battle is scored by its result: 1 for a clean win, less for each death, weighted by the worth of who died, and 0 for a loss. Picking by that average already avoids needless deaths, without a separate risk term.
4. **Neural network** (`NeuralNetwork/`). It scores the positions the search reaches instead of playing them out at random: a value network of about 108,000 parameters and a policy head of 17,000 that tells the search which moves to look at first. It learned from 21.6 million positions of battles played by the search, then from three generations of its own play. Inference is hand-written and compiled with Numba, about 20 µs per position, and there's no PyTorch in the app.
5. **Worth** (`SearchEngine/worth.py`, `sets.py`). For each Pokemon, short network-guided searches of three of yours against three of each boss Pokemon left in the run, with each Pokemon at the level, evolution and best moveset (from a precomputed table) it can have by then. A new party takes about 13 seconds.
6. **Best party** (`SearchEngine/party.py`, `matchups.py`). Stages that narrow the box with cheap estimates and decide with the app's own search: every party of the best 12 members, then the lead, the moves and the items, each change confirmed by a longer search. Duels built on the engine's damage and speed formulas keep each foe's best answer, combos like rain or Trick Room, and a lead that wins its matchup. It stops at 5 minutes at most; a box of 11 took 35 seconds in the app.
7. **App** (`backend/`, `frontend/`). A FastAPI backend runs the search in a background thread and streams the tree over a WebSocket. A React and TypeScript frontend draws it. Electron packages both, with its own Python, into a Windows installer.

## Results

Each comparison is paired: the same scenarios and the same random seeds on both sides. "Value" is the battle's score described above, averaged, with its 95% confidence interval.

| Change                                 | Measured on                         | Result                                                                                                                               |
| -------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| The network instead of random playouts | 900 hard battles, 10 s per decision | +0.052 ± 0.031 value, nearly all of it from fewer deaths                                                                             |
| The policy head                        | 13,500 battles, 0.1 s per decision  | +0.021 ± 0.008 value. It plays as well as without it at 12,500 iterations per decision, in 1.3 s of search per battle instead of 7.0 |
| The best party button                  | 33 sampled boxes, 64 battles each   | +0.34 ± 0.11 value over the scenario's own team against Gym Leaders, +0.17 ± 0.07 in the fights before them                         |
| Worth for each Pokemon                 | 160 battles against Roark's split   | Worth lost per win down from 82 to 43, and the win rate not lower (94.4% against 92.5%)                                              |
| No separate risk penalty               | 7 test positions                    | The right first move 99% of the time, against 56% with the penalty                                                                   |

**Known limits.** The search runs until you stop it, and it reaches "Settled" in about 7 to 9 seconds on average. The win chance it shows is careful: about 3 points lower than the battles really go, with about 0.15 more deaths per win. Double battles and the post-game aren't covered, and the app runs on Windows only. Everything that isn't done yet is in [KNOWN_GAPS.md](KNOWN_GAPS.md).

## Project layout

| Folder                  | What's in it                                                                       |
| ----------------------- | ---------------------------------------------------------------------------------- |
| `Engine/`, `Models/`    | The battle engine, the trainer AI, the battle array's layout                       |
| `DataBase/`             | Pokemon, moves, abilities, items, trainers, encounters, as JSON                    |
| `SearchEngine/`         | MCTS, battle scoring, worth, the moveset table and the best party                  |
| `NeuralNetwork/`        | The network, its compiled inference, and the tools that make its data and train it |
| `backend/`, `frontend/` | The FastAPI server, the React app and its Electron shell                           |
| `benchmarks/`, `tests/` | Measurements and the test suite                                                    |

The notes in `docs/` go deeper: [ENGINE_NOTES](docs/ENGINE_NOTES.md) (engine rules and settled decisions), [APP_NOTES](docs/APP_NOTES.md) (data files, commands, the app), [TESTING_NOTES](docs/TESTING_NOTES.md), [NN_PLAN](docs/NN_PLAN.md) (the network and how to retrain it), [WORTH_PLAN](docs/WORTH_PLAN.md) (worth) and [PARTY_PLAN](docs/PARTY_PLAN.md) (the best party). The measurements and the history of each step are in the `*_LOG` and `NN_MEASUREMENTS` files next to them.

## Sources

Mechanics are checked against these, not memory:

- **[pokeplatinum](https://github.com/pret/pokeplatinum)**: the decompilation of Pokemon Platinum, for the trainer AI and Gen IV mechanics.
- **[Pokemon Showdown](https://github.com/smogon/pokemon-showdown)**: the reference simulator, for tricky interactions.
- **[Pokemow](https://pokemow.com/Gen4/TrainerAI/)**: the Gen IV trainer AI, documented.
- **[Bulbapedia](https://bulbapedia.bulbagarden.net/)**: move, ability and item details.
- **Renegade Platinum's documentation** by Drayano: the hack's Pokemon, moves, trainers and encounters.
- **[Dynamic-Calc](https://github.com/hzla/Dynamic-Calc)**: how to read a Platinum save file.
- **[PokeAPI](https://github.com/PokeAPI/sprites)** and **Pokemon Showdown**: sprites and icons.

## Notes

A solo hobby project, built outside working hours to learn. Not affiliated with or endorsed by Nintendo, Game Freak or The Pokemon Company. The repository holds no game assets: `fetch_sprites.py` downloads sprites and icons from PokeAPI and Pokemon Showdown for local display, and an installer you build yourself bundles that local copy.
