# Best party: plan

Status: a plan, nothing built yet (2026-11-25). The decisions below are your call before Step 1.

**Goal:** a button in Setup that picks, for the selected trainer, the best party from the box: which six, who
leads, which held items, and the fewest level-ups that still make it a good fight. It has to finish in seconds,
on a weaker PC too: the battle search is what gets the compute.

## What it does

- **In:**
  - the box's living members (the Death Box is left out)
  - the run's bag (`bag` in `nuzlocke.json`: item to count)
  - the selected trainer (its team, items and terrain)
  - the split's level cap (`SPLIT_TOP`, the split's highest trainer level, which the network's data never puts
    my Pokemon above)
- **Out:** a suggestion next to the current party:
  - six members in order, the first one leading
  - each one's item and level ("16 → 18")
  - the expected win % and deaths, for the suggestion and for the current party
- **Apply** fills the Setup party with it. Leveling up and moving items in the game is yours to do.
- **Where:** a "Best party" button next to "Recompute worth" (`frontend/src/components/ConfigureView.tsx`). It runs
  in the background like worth: it doesn't start while a search runs, and starting a search stops it.

## Decisions (your call)

My pick comes first in each.

1. **How deaths are priced while picking.** A battle's value prices each death by the Pokemon's worth, and worth
   depends on the party, so the picker needs a price for every box member.
   - **The box's worth (my pick):** worth computed once with the whole box as the party. Each member's price
     is how much the rest of the run needs it, given everyone you have. Cached until the box or the trainer
     changes. How long it takes for a big box is measured in Step 1.
   - 100 for everyone: simplest, but then the picker won't prefer risking fodder over the ace.
   - Each candidate party's own worth: right, but seconds per party, too slow to compare thousands.
2. **Level-ups.**
   - Limited by the level cap only (my pick), or also by the Rare Candies in the bag.
   - "Fewest" means **the fewest levels that keep the battle within 0.01 of value (about 1 point of win %) of
     the best it can be with everyone at the cap** (my pick). The other way is a fixed price per level.
   - When a level-up reaches an evolution, it evolves (my pick, as the game does unless you cancel it), or both
     are tried.
   - Moves stay as they are. A move learned on the way is listed but not added (my pick for a first version).
3. **Members above the cap:** left out (my pick, the rule the network's data follows) or allowed.
4. **Items:** the bag's holdable items, up to their count, plus the items box members hold, since they can be
   moved (my pick). One per member.
5. **Party size:** always six when the box has six (my pick). A member that never gets sent in can't die, so
   bringing more can't make the battle worse.
6. **Apply:** changes the Setup party only (my pick), or also writes the new levels and items into the box.
7. **Time:** at most 30 s on the 7800X3D and 2 minutes on a weaker PC, with progress shown (my pick). If Step 1
   says that's not enough, the stages below get smaller.

## How it would work (Step 1 sets the numbers)

Trying everything is too much: a box of 20 has 38,760 parties of six, times 6 leads, times the items and levels.
So it goes in stages. Each one uses a cheaper estimate on a long list and hands a shorter list to a better one:

1. **Members:** each member's effect in this fight, measured like worth measures one fight (`_fight_effects` in
   `SearchEngine/worth.py`): 3v3 sub-battles of the box against the trainer's team, each a 50-iteration network
   search. The best K members go on (about 10 to 12).
2. **Parties:** every six of those K at their current levels, scored first by the network's single read of the
   battle's start, then the best few dozen by short network searches.
3. **Lead and items:** for the best few parties, each possible lead. Then items are handed out one at a time to
   whoever gains most, and a one-copy item goes to the member that loses most without it, like `share_items`
   in `SearchEngine/sets.py`. A member's candidate items are the ones its set table rows hold at this split
   (`DataBase/SetTable.json`) and the ones in the bag.
4. **Levels:** the best party with everyone at the cap, then levels are taken back one at a time from whoever
   loses least, as long as the value stays within 0.01. A member whose level doesn't matter stays where it is.
5. **Check:** the suggestion and your current party are both searched longer, on the same seeds. If the
   suggestion isn't clearly better, it says to keep yours.

## Steps

- **Step 1: measure the estimates** (a benchmark, about an hour of PC).
  - On full battles from the bench set's scenarios (party against trainer), how well do these rank parties
    against battles played out: the network's single read, and 50- and 200-iteration network searches?
  - How long does each take?
  - How long does the box's worth take for 10, 20 and 40 members?
  - Like `benchmarks/worth_net.py effects`, but with whole parties. This decides each stage's estimate and size.
- **Step 2: the picker** (`SearchEngine/party.py`, plain Python plus the network), the stages above, with
  tests:
  - a box of six comes back whole
  - the dead and the over-cap are left out
  - no item is given twice
  - levels never go down or over the cap
  - a trainer the engine can't run is refused (`trainer_lacks`)
- **Step 3: does it pick well?**
  - Boxes are made with the sampler: a scenario's team plus extra Pokemon of its split, 8 to 30 members.
  - Played battles with the app's search compare the suggestion with three others:
    - the scenario's own team
    - random parties from the box
    - on small boxes, the best of all parties by longer searches
  - Measured: wins, deaths, worth lost and levels used.
  - Gate (your call): for example, never worse than the scenario's team, and close to the best of all parties.
- **Step 4: the app.** `POST /best_party` runs the job in its own thread like worth, with its progress on the
  websocket, stopped by a search. Then the button, the suggestion dialog and Apply.
- **Step 5:** the notes, `KNOWN_GAPS.md` and the installer.

## What it builds on

- **Worth's measurements:** its sub-battles and their network search (`SearchEngine/worth.py`, about 2.8 ms a
  sub-battle). The network's single read takes about 14 µs, and under 0.4 ms with building the battle (2,880
  sub-battles in 1 s; `docs/WORTH_LOG.md`, "Worth with the network").
- **Items:** `sets.table_set` and the set table, and `share_items` for one-copy items.
- **Evolutions and moves:** `_evolve_projected` and `evolution_works` say what a level-up evolves into, and
  `_projected_moves` says what it teaches.
- **The battle:** `build_battle` and the trainer's entry (`TRAINERS` in `NeuralNetwork/scenarios.py`).
- **The app's search speed:** about 6,000 iterations a second on a six-against-six battle at Roark (the README's
  screenshots: 156,749 iterations in 25 s).

## Risks

- **The single read ranks poorly on its own:** a rank correlation of 0.6 to 0.7 against played sub-battles, so
  it only narrows the list and the searches decide.
- **Noise against the 0.01 line:** seeing whether one level is worth 0.01 needs enough iterations or seeds.
  Step 1 says how many.
- **Under-leveled parties** are outside the network's data, which keeps my team at the trainer's top level -3
  to +2, so its reads there are less sure.
- **Big boxes late in a run** (40 to 60 members): stage 1 has to cut hard.
- **Double battles** aren't supported, so their trainers are refused, as in Analyze.

## Rules that hold

- The battle search stays single-threaded and its settings don't change. The picker only calls it.
- Nothing in `Engine/` changes.
- Work done before the battle stays fast, on a weaker PC too.
