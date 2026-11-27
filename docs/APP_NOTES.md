# App, tracker and data notes

Read before frontend, backend, Tracker, box, installer or database-import work. Moved out of `CLAUDE.md`.

## Data files

- `DataBase/`: JSON databases (`PkDB`, `MoveDB`, `AbilitiesDB`, `ItemDB`, `TrainerDB`) plus the
  `*.py` name-to-int enums. `TrainerDB.json` is the source of truth for trainer teams and items.
  `PkDB.json`'s `learnset`, `tutor` (what the Move Tutor and Special Tutors lists teach it, kept for the
  frontend), `tms` (its TM and HM moves in TM order, RP's compatibilities), `wild_items` ([item, chance %]
  pairs, ItemDB's spelling) and `female_share` (two-gender species only) come from the sheet's DEX tab.
  `Utils/build.py` builds a battle array from team dicts, for the backend's `/start`, `benchmarks/` and
  `NeuralNetwork/scenarios.py`. `support.py`: what a trainer's team needs that the engine can't
  run yet (`NOT_IMPLEMENTED`, `TRAINER_ITEMS`).
  `EncounterDB.json`: what can be met per location, for the Tracker tab, plus the evolution lines for
  its species clause. A location is the summary's met location ([pp] `header.json`'s `locationName`),
  not the sheet's block. `ItemLocationDB.json`: where each item and TM/HM is picked up, for the
  Tracker's Items tab, by those locations in story order (one entry per pickup). No plates: they only come
  after the Champion, when a Nuzlocke is over. Of the key items it keeps
  only the rods: with HM03 they unlock the Pokémon tab's rod and Surf tables (`METHOD_NEEDS` in
  `lib/nuzlocke.ts`). A locked table is dimmed and left out of "Can still catch", but stays pickable.
- `UserData/box.json`: my saved Pokemon box, death box included (`dead` on an entry). The installed
  app keeps its own in `%APPDATA%\Nuzlocke Optimizer`, empty on first launch (the installer never
  bundles `UserData`). `UserData/nuzlocke.json`:
  the run in the Tracker tab (gitignored, the installed app keeps it in the same folder).
- `NeuralNetwork/data/loop_gen3_policy.npz`: the network the app's searches score their leaves with
  (`APP_MODEL` in `backend/main.py`, `NN_PLAN.md` Step 9), with a policy head that guides them (PUCT below the
  first decision, `APP_PUCT_C` and `APP_PRIOR_EVEN` in `SearchEngine/models.py`, Step 10). A model without a head
  searches with UCB. Only the app's battle search uses the policy. The warm-up or the first search loads it once,
  and each search gets its own buffers. A missing, broken or mismatched file leaves the searches on rollouts,
  and only the backend log says so (your call: the app doesn't show which one runs). The worth computation
  searches with the network too (`NET_ITERATIONS`, UCB, no policy); without it worth isn't computed, every
  member counts as 100 and a toast says why. The installer leaves `NeuralNetwork/data`'s test sets out (`TEST_SETS` in
  `frontend/electron/build_python.py`), and its smoke test fails when the bundled network doesn't load.

## Commands

- Run everything: `dev.bat` (backend on :8000, Vite frontend). It sets `PBO_SEED=37`, so its searches
  repeat; without `PBO_SEED` (the installed app, `electron:dev`) they're random.
- Desktop app (in `frontend/`): `npm run electron:dev` (Vite + Electron + the .venv backend on a
  free port, no backend hot reload); `npm run electron:preview` loads the built `dist/` instead.
- Installer (in `frontend/`): `npm run dist` → `frontend/release/Nuzlocke Optimizer Setup x.y.z.exe`
  (fetches sprites, builds, bundles Python with the .venv's package versions, runs electron-builder)
- Offline sprites: `python fetch_sprites.py` → `frontend/public/sprites/` (gitignored, skips files
  it has). `npm run dist` runs it.
- Benchmark / profile: `python main.py` (see the run\_\* functions)
- A search that hung: every search saves its start, seed, cap and network to `last_search.npz` in the log folder
  (`logs/` for dev.bat, `%APPDATA%\Nuzlocke Optimizer\logs` for the app); a backend start moves it to
  `prev_search.npz`, beside `backend.prev.log`. `python -m backend.replay_search [file.npz]` reruns it
  with the same seed and prints the count every 5 s. The app shows "Backend not responding" once the
  WebSocket and `/health` both go quiet; Electron's Restart backend kills it and starts it again on the same port.
- Full benchmarks: `python -m benchmarks.run quick` (search speed, network kernels, ~1.5 min), `all`
  (~8 min) or section names; `--smoke` only checks they still work. Extras only when named:
  `compile`, `quality25k`, `tuning` (the search's `c` values, `docs/NN_LOG.md` Step 1a, ~2 h). `--long` gives `docs/NN_MEASUREMENTS.md`'s full tables (~1.5 h). Each report records
  the machine and the change against earlier runs of the same length. The `training` section needs
  `pip install -r requirements-train.txt`.
- Numba cache: the backend turns it on (`Utils/jit_cache.py`, `.numba_cache/backend/<hash of the
sources>`, `NUMBA_CACHE_ON=0` opts out; the installed app uses `%LOCALAPPDATA%`). `python main.py`
  runs uncached unless `NUMBA_CACHE_ON=1` (see `Utils/jit.py`); pytest runs with JIT off.
- After adding a trainer or an item pickup by hand: `python fetch_sprites.py` for any new sprite or icon
- Refresh the save file's id tables (after a species, move, item or location is added or renamed):
  `python -m DataBase.import_save_ids [enums.js]`

## Generated data

- `DataBase/EncounterDB.json`, `TrainerDB.json` and `ItemLocationDB.json` came from the RP sheet through
  importers that `ecd4903` removed. They're edited by hand now; `tests/test_database.py` checks their shape
  (story order, evolution lines, rival variants, pickup ids).

- `frontend/src/lib/saveIds.ts` is generated by `DataBase/import_save_ids.py` from hzla's Dynamic-Calc
  (`js/enums.js`): what a Platinum save's ids mean, in our names. A wrong name is fixed there (`RP_MOVES`,
  `MOVE_ALIAS`, `ITEM_ALIAS`, `FORMS`), then re-imported.

## Conventions

- Trainer data belongs in `TrainerDB.json`, never in UI state.
- A rival variant's `if_starter` / `if_player` come from the sheet's split tabs (ROARK SPLIT to CHAMPION SPLIT). Never read them
  off the key's `-P/-T/-C`: that letter is your starter for Barry only (`Lucas 1-P` is met if you chose
  Chimchar).
- Species clause: a line is taken by the starter, a tracker row marked Caught or Dead, or anything in
  the PC box or death box. Missed doesn't take it. A Pokemon in the box with no tracker row can still
  be logged once. Deaths sync both ways by line and save at once, and so does everything done on the
  Tracker tab (it has no Save button); other box edits, party edits included, wait for Save or a search
  starting.
- Tracker and box: picking a Pokemon opens `BoxEditor` as a new catch, storing it adds the box entry and
  the row together, Cancel logs nothing. A line already in the box is only logged, no popup. Clicking a
  caught one edits its box entry, where the species changes only through the evolve buttons (`evolutions` in
  EncounterDB, from the STATS tab), and so does a right-click in the box. Clearing a row also
  takes it out of the box and party. A box entry and its party copy (matched by name) follow each other's
  edits, held item included.
- A new catch starts from `catchDraft` (`lib/nuzlocke.ts`): the level is the low end of the table clicked,
  the moves follow [pp] `BoxPokemon_SetDefaultMoves` and refill with the level until a move is edited, a
  move not in MoveDB is left out (it would stop a search with a `KeyError`), and the ability stays empty
  when the species has two.
- The Tracker's Pokémon tab is three groups, each in story order: Caught (dead ones too), Available, Missed.
- The bag (`bag` on the run, the Tracker's Bag tab) is what I own of each holdable item, held ones included.
  Ticking an item pickup on the Items tab adds one and unticking takes one out (`withBag`); rods and TMs
  never go in. A run saved before the bag existed gets its ticked pickups once, on load
  (`_bag_from_pickups`). In Setup a party Pokémon can only hold what the bag has left after the rest of
  the party (`partyItems`), plus what it already holds. Box Pokémon outside the party don't count.
- Setup's Opponent panel lists one split at a time. The split isn't saved: it follows the selected trainer
  (`last_trainer`), so ‹ › roll over into the next split. The splits come from `TrainerDB.json`'s order,
  the panel's colour from `splitColor` (`lib/format.ts`): the Gym Leader's type, gold for the Champion.
- `"genderless": true` in `PkDB.json` comes from [SD] `gender: "N"` and [pp] `GENDER_RATIO_NO_GENDER`, which
  agree on every species. The box popup offers only "—" for those and only ♂ / ♀ for the rest.
- The box stays `null` until the real box has loaded (`lib/useBox.ts`), and an unreadable `box.json` or
  `nuzlocke.json` is an error, never an empty answer: both are saved whole, so an empty answer would
  overwrite the real file.

## Importing a save

- The box's Import button reads a Platinum `.sav` or DeSmuME `.dsv` in the browser (`lib/saveReader.ts`,
  after Dynamic-Calc's `savereader.js`, Platinum only; it reads all 18 boxes, his stops at 17). Nothing is
  sent to the backend until the preview is confirmed, then the box and the run save at once.
- The merge is `planImport` (`lib/saveImport.ts`). A save Pokémon matches a box entry by evolution line and
  overwrites it, an older save included (the preview shows old → new). Nothing is ever removed. EVs aren't
  read: my RP version gives none.
- The game's last PC box (18) is the death box. An import never revives: dead in the app stays dead.
- Exp: the box keeps the save's total (`exp`), the popup shows and edits it as "To next Lv." (`lib/exp.ts`,
  PkDB's `growth` and `base exp` from [pp]). Empty means unknown: it doesn't level up in a search. A new catch
  starts at its level's exp, and a level changed by hand starts that level over.
- Tracker: a line already on it only gets its species updated. Otherwise the met location's row is filled
  when it's open and its tables hold that line. Route 201 is the starter's encounter: a starter line met
  there becomes the starter when none is chosen, anything else met there gets no row. Items stay manual.

## Frontend conventions

- Node popup HP shows bracket ranges ("50%-74%"), not exact values, because outcomes are
  grouped by bracket.
- Win probability is the primary metric. Visit counts are secondary and shouldn't compete
  visually with it.
- The outcome pane has one dropdown per thing the foe did, so a real game's state is easy to find. Only the view splits
  them: the search still merges moves that leave the same state, and a state shows under each move that can reach it.
  The move picked stays on the path (`pathMoves`) and Continue uses it.
- Auto-continue (the top bar's switch, on by default, kept in `localStorage`): picking an outcome starts the search
  again from it, with the node's HP. Off, a click only opens the outcome. Continue from here stays for the real HP,
  and restarts the search from the node on screen either way.
- A search has no iteration count to set. The top bar says "Memory limit" when it stopped to keep the machine's
  memory free (`stopped_by` on the websocket).
- The top bar says "Settled" while the search goes on (`settled` on the websocket, `SettledPick` in
  `SearchEngine/helper.py`): the Best move and its value stopped changing, so it can be acted on. It goes away if either
  changes, and it's only read when the search uses the policy, which is what its rule was measured with.
- A party card's Worth (`PokemonConfig.worth`, `docs/WORTH_PLAN.md`) is the price of that Pokemon's death for the
  search, empty meaning 100. It lives in the party state only, never in `box.json`: it depends on the party and
  on how far the run has got. Setup computes it by itself (`POST /worth`, `SearchEngine/worth.py`) 1.5 s after
  the party, trainer, starter or player changes and after a search ends; Recompute worth forces it. It runs in
  its own thread only while no search does, a search stops it, and a new request replaces it. Only the job this
  page started fills the party, and a worth typed by hand (`worth_manual`) stays until the box is cleared.
  Sub-battle values are cached in `worth_cache.json` next to the box, keyed with the network's file name. A
  later split's set is the best entry of the member's row in `DataBase/SetTable.json` (`python -m
  SearchEngine.set_table`, shipped with `DataBase/`) that it can learn and hold, taken as it is
  (`sets.table_set`); with none, its projected moves. Since 2026-11-25 (`docs/WORTH_LOG.md`); before, the
  sub-battles were rollout searches and the sets were judged in battles, tens of minutes for a new party.
- Setup's Best party button (`docs/PARTY_PLAN.md`, `SearchEngine/party.py`): `POST /best_party` sends the box as
  Setup has it (unsaved edits included), the bag and the party, and the pick comes back on the websocket
  (`best_party`). It waits for the warm-up, then takes up to 5 minutes; a click on the running button or a search
  stops it, and worth waits for it. Only the pick this page started opens `BestPartyDialog`. Apply asks first
  about each evolution and each doubtful move (the odds both ways), then changes the party and its box entries
  like a party edit (unsaved until Save or a search), ids matching the box entries since an evolution renames.
- Types for backend payloads live in `frontend/src/types.ts`. Keep them in sync with
  `backend/serializer.py` and `backend/main.py`.
