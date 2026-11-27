# Best party: plan

Status: Steps 1 to 3d done (2026-11-26). The picker is `SearchEngine/party.py` with its duels in
`SearchEngine/matchups.py`, tested in `tests/test_party.py` and `tests/test_matchups.py`. It passed Step 3's
gate, then the tighter level line, the rules before the Gym Leader (decision 8), fixes 1 and 2 and the logic
were each measured again. Step 3d: the cap for the Gym Leader, and what the app asks about. Step 4 (the app)
is built: the Best party button in Setup, its dialog and Apply. Step 5 is done: the notes, and the 1.0.1
installer, whose bundled backend picks a party.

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

## Decisions

My pick comes first in each. You took my picks on 2026-11-26, and set the 5-minute limit (7).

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
   - A level-up move on the way is learned when it raises the odds, and skipped when it doesn't (your call,
     2026-11-26). With an empty slot it's learned anyway, as the game does.
   - **For the Gym Leader, everyone goes to the cap** (your call, 2026-11-26, Step 3d). That replaces the 0.01
     line above, which Step 3 measured costing 0.040. The last split's Elite Four and Champion do the same
     until they get their own rules. Before the Gym Leader, decision 8 holds.
   - **The app asks before each evolution and each doubtful move** (your call, 2026-11-26, Step 3d), with the
     odds both ways. A move is doubtful when it leaves the member needing more hits on one of the trainer's
     Pokemon (Wake's Yawn in place of Scald). An evolution's other way is the member held off: it waits for a
     move only its unevolved form learns by the cap, then evolves, or doesn't evolve at all.
3. **Members above the cap:** left out (my pick, the rule the network's data follows) or allowed.
4. **Items:** the bag's holdable items, up to their count, plus the items box members hold, since they can be
   moved (my pick). One per member.
5. **Party size:** always six when the box has six (my pick). A member that never gets sent in can't die, so
   bringing more can't make the battle worse.
6. **Apply:** changes the Setup party only (my pick), or also writes the new levels and items into the box.
   As built (Step 4): the box entries change too, the way any party edit changes them (unsaved until Save or a
   search starts). A box entry and its party copy follow each other by name, so a party-only Apply would cut
   an evolved member off from its entry, and the next edit of its card would write into the box anyway.
7. **Time, each time the button is pressed:** never over 5 minutes, on any PC (your call, 2026-11-25). When it
   reaches 5 minutes it stops and shows the best party found so far. The aim is about 30 s on the 7800X3D and
   under 2 minutes on a weaker PC, with progress shown. If Step 1 says that's not enough, the stages below get
   smaller. Step 1's hour is a one-time measurement while building it, not part of the button.
8. **Fights before the Gym Leader** (your call, 2026-11-26). The Gym Leader sets the cap, and a member that
   passes it before then can't fight the Gym Leader. So every other fight of a split (`before_the_boss`) has
   these rules. The last split is the exception: its Elite Four and Champion get their own rules later, and
   keep the Gym Leader's until then.
   - **Kept back:** a member this fight's exp could take past the cap isn't brought. The most a fight can give
     is as if the member beat every foe alone: base exp × level / 7, × 1.5 for a trainer. A Lucky Egg isn't
     counted, since you never use one. An unknown exp counts as the most it could be, one short of the next
     level, and so does the exp at a level it's raised to.
   - **Levels:** the parties are compared at their own levels. A level-up never goes so high that this fight
     could take the member past the cap. The levels are the fewest that still win cleanly: at least 98% wins
     and at most 0.05 deaths in a win, by the 1,000-iteration search on 4 seeds. A move learned by choice is
     skipped below its level.
   - **No clean win without the kept-back members:** it tries again with them, and warns which ones could pass
     the cap. With no clean win even then, the Gym Leader's rule applies.

## How it would work (Step 1 sets the numbers)

The first draft. "Step 2's design" below replaces it with Step 1's numbers.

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
- **Step 1b: leads and big boxes** (your call, 2026-11-26: Step 1's boxes were 8 to 12, and its lead numbers
  were mostly noise). `python -m benchmarks.party_eval leads --long`, `big --long` and `worth --sizes 60`,
  about an hour.
  - Leads: c0's six leads on Step 1's 27 boxes, a first pass of 16 battles each, then 128 in all on the close
    boxes. Which estimate picks the best lead: the read, the app's search on 1 to 8 seeds (200 and 1,000
    iterations) or 1 to 2 (5,000), and 1 to 8 played battles at 200 iterations a decision.
  - Big boxes of 20, 30 and 45, one per split. After a screen of every member's effect in the fight, four ways
    pick a party, and each pick is played 64 times against random parties:
    - "top 6": the six with the most effect
    - "every 12": every party of the first 12, by the 200-iteration search, the best 20 again by the
      1,000-iteration one on 4 seeds
    - "read cut 18": the same from the first 18, the read's best 300 first
    - "12 + swaps": from every 12's pick, the best one-member swap with the whole box while one gains 0.005
  - The box's worth for 60 members.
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
  - As run (2026-11-26): `python -m benchmarks.party_eval gate --long`, 27 boxes of 8, 20 and 30 members, one
    per split each, every arm played 64 times. The arms are:
    - the pick
    - the same six at the cap, and at their own levels: what the level line costs, and what the level-ups add
    - the scenario's team as drawn
    - two random parties
    The best of all parties isn't played, since Step 1b already compared the party stage with wider searches.
    The gate is the one I proposed: not worse than the team on average, and at least +0.1 over random parties.
- **Step 3b: fixes 1 and 2** (your call, 2026-11-26), then Step 3 again:
  - **Fix 1:** a move or item change is kept only when the 1,000-iteration search on 4 seeds confirms it. That
    search checks the 3 best changes by the short search, and the change must gain 0.005 there too.
  - **Fix 2:** before the Gym Leader, the levels are taken back while the wins stay within 1 point and the
    deaths in a win within 0.1 of the highest levels'. That replaces the fixed 98% and 0.05, which the estimate
    rarely met. Members kept back are brought in a second pass only when the first pick loses battles or
    members, and that pick only wins when it's better by more than those margins.
  - The level check stays at 4 seeds.
  - Step 3 runs again with a third kind of box: a fight before the Gym Leader with the box raised to 0 to 2
    levels under the cap, its exp anywhere in the level, where the kept-back rule matters.
- **Step 3c: the logic** (your call, 2026-11-26: the logic narrows and blocks, the search decides, all
  combos). Plain Python with the engine's own formulas: its damage estimate (`_estimate_move`, which takes
  the weather and the screens) and its speed order (`_speed`, with the weather, stat stages and Tailwind).
  - **Matchup grid:** each member against each Pokémon of the trainer, as `worth._duels` scores the items:
    who moves first (priority moves too), how many hits each side needs, and who wins the duel.
  - **Coverage:** a party's answer to each foe is its best duel against it. A party that leaves a foe with no
    answer is dropped before the search, as long as enough parties answer them all.
  - **Combos**, each a duel run in its conditions:
    - weather: a setter (Drizzle, Drought, Sand Stream, Snow Warning, or Rain Dance, Sunny Day, Sandstorm,
      Hail, longer with Damp Rock, Heat Rock, Smooth Rock, Icy Rock) and the members that use it (Swift Swim,
      Chlorophyll, Sand Veil, Snow Cloak, Rain Dish, Ice Body, Hydration, Dry Skin, Solar Power, Flower Gift,
      Leaf Guard, Thunder, Blizzard, Solar Beam, Weather Ball, the boosted Water and Fire moves)
    - the trainer's own weather (Roark's Nosepass sets sand): the duels in it, and its chip damage
    - Trick Room: a setter and slow members, the speed order reversed
    - screens: Reflect and Light Screen (longer with Light Clay), the foe's hits on the partners halved
    - Baton Pass: a member with Baton Pass and a boost move (`packages.BOOSTS`), its partner's duels with the
      boost
    - Tailwind: the partners' speed doubled
  - **Where:**
    - Members: the cut also keeps each foe's best answer.
    - Parties: the coverage filter, and a party with a working combo makes the shortlist for the long search
      even when the short one ranks it lower.
    - Leads: the members that win the duel with the trainer's first Pokémon, or all six when none does.
    - Moves and items: a change that turns a won duel into a lost one is refused.
    - The result: what each member beats ("beats Nosepass and Cranidos, moves first"), and the party's combos.
  - **Measured** like Steps 1b and 3, on the gate's boxes and played battles: the search alone against the
    search with the logic, part by part. A part stays when it helps, or matches with less time or noise.
  - **Built** (2026-11-26):
    - the duels: `SearchEngine/matchups.py`, tested in `tests/test_matchups.py`
    - the wiring: `best_party(..., logic=True)`, off by default until it's measured. The result says what
      each member beats, with or without logic
    - the measurement: `python -m benchmarks.party_eval gate --long --reuse <the fixes' json>` keeps that
      run's prices, picks and battles, and only picks and plays with the logic (about 10 minutes)
- **Step 3d: the cap and the choices** (your calls, 2026-11-26). Built:
  - For the Gym Leader (and the last split, for now), the levels stage keeps everyone at the cap. The old rule
    (`LEVEL_LINE`) is removed (your call, 2026-11-26).
  - After the check, `_choices` measures what the app will ask about, each one alone with the rest of the pick
    as it is, by the 1,000-iteration search on 8 seeds like the check:
    - **Doubtful moves** (`_doubts`): a move learned by choice that leaves the member needing more hits on one
      of the trainer's Pokemon in the duels. Measured: the pick without that move.
    - **Evolutions** (`_hold_off`): each one on the way. Its held-off versions: waiting for each move only the
      unevolved form learns by the cap (then evolving at the next level-up, while still under the cap), and
      not evolving at all. The moves learned by choice stay where the held path offers them too, and the
      awaited moves are learned when they gain (the moves stage's rule). The best held-off version comes back.
  - The result: each learned move's `doubt` and `without`, each member's `evolves` with its `held_off`.
  - No gate run: the pick itself only changes by the cap rule, which Step 3 already played ("pick at its
    top").
- **Step 4: the app.** `POST /best_party` runs the job in its own thread like worth, with its progress on the
  websocket, stopped by a search. Then the button, the suggestion dialog and Apply. Apply opens a pop-up with
  a yes or no for each evolution and each doubtful move, the odds both ways, each set to the better one, and
  applies what you pick. Changing two at once isn't measured together. A doubtful move starts on No unless
  it's clearly better: 1 point more wins or 0.1 fewer deaths, the lines before the Gym Leader (your call,
  2026-11-26, since the estimate misjudged Wake's Yawn).
  - **Built** (2026-11-26):
    - backend: `POST /best_party` (the box as Setup has it, the bag, the Setup party, the trainer, starter and
      player) and `POST /best_party/stop`, the job's status as `best_party` on the websocket. It waits for the
      warm-up before its 5 minutes start, stops a worth job, and `/worth` waits for it. A search stops it.
      The box's prices fill worth's sub-battle cache. Tested in `tests/test_backend.py`
    - frontend: the Best party button next to Recompute worth, with the stage while it runs (a click stops
      it), `BestPartyDialog.tsx` (the pick, what each member learns and beats, the notes) and its pop-up,
      `lib/bestParty.ts` (the choices and Apply)
    - Apply: the party in the pick's order, and the box entries with the same changes (decision 6). An item
      moved from a box Pokémon outside the party leaves it
    - Run in the real app (Gardenia, 11 members): 35 s after a 3-minute compile wait, Pidgey's pop-up
      offered holding off for Air Slash (76% wins against 73%), and Apply filled the party and the box
- **Step 5:** the notes, `KNOWN_GAPS.md` and the installer.
  - **Done** (2026-11-27): `CLAUDE.md` lists this file, the README describes the button and its gate result,
    `docs/APP_NOTES.md` its conventions, `KNOWN_GAPS.md` what the choices don't measure. The app is 1.0.1
    (`frontend/release/Nuzlocke Optimizer Setup 1.0.1.exe`). Its bundled backend, run from `win-unpacked` on
    a temp box with an empty Numba cache, picked the same party as the dev run against Gardenia: 205 s of
    first-start compile, then 25 s.

## Step 1 results (2026-11-26)

`python -m benchmarks.party_eval rank --long` and `worth` (`benchmarks/results/2026-11-26_1222_party_eval_rank.md`,
`2026-11-26_1153_party_eval_worth.md`). 27 boxes, three per split, each of 8 to 12 Pokemon from the sampler for one
of the split's bosses. 15 candidates per box, each played 32 times by the app's search at 1,000 iterations per
decision with the policy (1 s a battle). 9 boxes were left out because every candidate won or every one lost
(both Roark-0 and -1, all of Byron's), so 18 count. How much it loses: the played value of an estimate's pick
against the best of the box's candidates.

**Parties** (9 random parties of six per box; a random pick loses 0.199; the two halves of the seeds agree at 0.74):

| Estimate | ranks like played (Spearman) | its pick loses | picks the best | time each |
| --- | --- | --- | --- | --- |
| network's single read | 0.58 | 0.093 | 4 of 18 | 0.04 ms |
| 50-iteration search, no policy | 0.65 | 0.074 | 4 of 18 | 2.4 ms |
| 200-iteration search, no policy | 0.71 | 0.053 | 6 of 18 | 9.6 ms |
| 200-iteration search, the policy (as the app) | 0.73 | 0.052 | 6 of 18 | 11 ms |
| 1,000-iteration search, the policy | 0.73 | 0.036 | 10 of 18 | 61 ms |

- The single read already halves a random pick's loss. The app's 200-iteration search cuts it to a quarter, its
  1,000-iteration one to under a fifth. All of them are cheap, so trying every party of a 12-member box is
  affordable.
- **Leads** weren't measured well: a random lead loses 0.080, but the battles' noise alone gives 0.050 (the
  same battles dealt out to the leads at random), and 32 battles each rank the six leads only at 0.26 against
  each other. Yet in about a third of the boxes the lead changes the wins by 25 to 50 points (Gardenia-2:
  Sunflora 75%, Beautifly 22%). So Step 1 can't say which estimate picks the lead: Step 1b.
- **Levels:** up to 3 levels for every member gained +0.140 played on average (-0.071 to +0.448). The estimates
  see about half of it (+0.05 to +0.08), though the direction matches in 13 to 16 boxes of 18. So a level-up
  rule on the estimates' scale needs its line at about half: 0.005 for 0.01 played.
- **Noise:** two seeds of the same search differ by 0.005 to 0.009 (0.020 at 50 iterations), the same size as
  the level line: level decisions need several seeds.
- **The box's worth** before Roark (the most fights left), with 60 sub-battles a fight: 14 s for 10 members,
  15 s for 20, 16 s for 40. With 10 sub-battles per member a fight: 18, 35 and 70 s. The member screen (one
  fight, 10 to 30 sub-battles per member): 0.2 to 2.3 s.

## Step 1b results (2026-11-26)

`python -m benchmarks.party_eval leads --long`, `big --long` and `worth --sizes 60`
(`benchmarks/results/2026-11-26_1314_party_eval_leads.md`, `2026-11-26_1343_party_eval_big.md`,
`2026-11-26_1345_party_eval_worth.md`), 56 minutes in all.

**Leads:** c0's six leads on Step 1's 27 boxes. 14 were left out after a first pass of 16 battles, because
every lead won cleanly or every one lost. The other 13 played 128 battles per lead, and the two halves of the
battles now agree at 0.60.
- **The lead matters.** A random lead loses 0.074 against the best one, where noise alone would give 0.029. The
  best and worst leads are 14 points of wins apart on average, and up to 39 (Fantina-2: Camerupt wins all 128
  without a death, Pelipper 73%).
- **The searches pick about equally well**, each cutting a random lead's loss about in half. More seeds, more
  iterations or a few played battles didn't do better, and with 13 boxes a difference of 0.01 is noise:

| Estimate | ranks like played (Spearman) | its pick loses | wins lost (points) | picks the best | time each |
| --- | --- | --- | --- | --- | --- |
| network's single read | 0.24 | 0.040 | 3.8 | 3 of 13 | under 0.1 ms |
| 200-iteration search | 0.42 | 0.028 | 2.3 | 5 of 13 | 11 ms |
| the same on 4 seeds | 0.46 | 0.035 | 2.6 | 5 of 13 | 44 ms |
| 1,000-iteration search on 4 seeds | 0.55 | 0.040 | 3.7 | 4 of 13 | 235 ms |
| 5,000-iteration search | 0.42 | 0.043 | 4.1 | 4 of 13 | 334 ms |
| 8 played battles, 200 iterations a decision | 0.33 | 0.027 | 3.9 | 5 of 13 | 1.6 s |

**Big boxes:** 27 boxes of 20, 30 and 45, one per split each, at the levels the sampler drew. Roark-20 and -30
were left out because every pick won cleanly, so 25 count. Each way's pick was played 64 times:

| Way | 20 members | 30 | 45 | all 25 | wins | time |
| --- | --- | --- | --- | --- | --- | --- |
| top 6 | 0.606 | 0.647 | 0.714 | 0.658 | 84% | under 0.1 s |
| every 12 | 0.694 | 0.663 | 0.757 | 0.707 | 85% | 19 s |
| read cut 18 | 0.669 | 0.643 | 0.795 | 0.706 | 84% | 20 s |
| 12 + swaps | 0.684 | 0.663 | 0.779 | 0.711 | 84% | 24 s |
| random party | 0.292 | 0.303 | 0.286 | 0.293 | 42% | – |

- Every way that searches is far ahead of a random party (+0.41), and ahead of just taking the six with the most
  effect (+0.05).
- **Up to 30 members, the cut to 12 is as good as anything tried. At 45 it starts to lose:** the read's cut of
  18 gained +0.038 ± 0.023 over it, and all 9 of its picks used members the 12 left out.
- Swaps didn't help on average (+0.004 ± 0.011) and took longer. Once they made the pick worse (Volkner-45: 0.99
  down to 0.84), because a gain of 0.005 on 4 seeds is within the noise.
- The ways' picks differ by 0.1 to 0.2 in single boxes, some of it the 64 battles' noise.
- The screen takes 1.4 s for 20 members, 2.0 for 30 and 3.4 for 45 (at most 4.9 s), and 4.3 s for 60.

**The box's worth for 60 members** before Roark: 19.5 s with 60 sub-battles a fight (118 s with 10 per member,
too slow). Each member then sits in only 3 sub-battles a fight, so a big box's prices are rougher.

## Step 2's design (from Step 1, your OK first)

Times are for the 7800X3D. A weaker PC 2 to 3 times slower stays under the 5 minutes. Step 1b can still change
stage 1 (big boxes) and stage 3 (leads).

0. **Prices:** the box's worth (the whole box as the party, 60 sub-battles a fight), about 15 s (20 s for 60
   members), cached until the box or the trainer changes.
1. **Members:** a box over 12 living members keeps the 12 with the most effect in this fight (30 sub-battles
   per member, up to about 5 s). Up to 12, everyone stays. Over 30, it also keeps the first 18 for stage 2's
   second list (Step 1b).
2. **Parties:** every six of those 12 (924 at most), with everyone at the cap, since the goal is the best the
   party can be. Each scored by the app's 200-iteration search (about 10 s), the best 20 again by its
   1,000-iteration search on 4 seeds (about 5 s), and the best 3 go on. Over 30 members there's a second list
   (Step 1b): every six of the 18 (18,564), the read's best 300 by the 200-iteration search. Both lists' best
   20 go to the 1,000-iteration search together (about 20 s more). Step 1b tried each list alone, not the
   two together, so Step 3 checks that.
3. **Leads:** each of the six in front, by the 200-iteration search on 4 seeds (about 1 s for 3 parties). Step
   1b: its pick loses about 0.035 against the best lead, half a random lead's loss, and nothing tried did
   better.
4. **Moves** (your call, 2026-11-26): the level-up moves offered on the way to the cap, each tried in place of
   each of the member's moves, by the 200-iteration search on 2 seeds. The change that gains the most is kept,
   one at a time while one gains 0.005, and the other moves are skipped.
5. **Items:** given out one at a time to whoever gains most, by the 200-iteration search on 2 seeds; a one-copy
   item to whoever loses most without it (a few seconds).
6. **Levels:** from the cap, a level taken back at a time from whoever loses least, by the 1,000-iteration
   search on 4 seeds, while the party stays within 0.0025 of its value at the cap. That was 0.005 until Step 3
   measured it costing 0.020 played, twice the 0.01 aimed at (your call, 2026-11-26: tightened).
   Roughly 1.5 s a step. A member that learned a move doesn't go below the level that teaches it. Replaced in
   Step 3d: everyone at the cap.
7. **Check:** the pick and the current party by the 1,000-iteration search on 8 seeds; if the pick isn't ahead,
   it says to keep yours.

About a minute in all with the box's worth, about 1.5 minutes for a box over 30, half that once the box's
worth is cached. If a stage runs over its share of the 5 minutes, it stops with the best it has.

## Step 2 notes (2026-11-26)

`best_party(box, trainer, starter, player, bag, net, current=...)` in `SearchEngine/party.py` runs the design
above. Its estimates (`Fight`) are the app's own: the battle as `/start` builds it (the trainer's items and
terrain), the network's read, and the search loop of `backend/main.py`'s `_mcts_worker` (the policy at the
tree), pruned as `mcts_loop`, which Steps 1 and 1b measured with. Nothing in the search changes.

Choices made inside the design (tell me if one should go another way):
- **Leads:** the 3 parties each get their best lead, then the 1,000-iteration search on 4 seeds keeps one.
- **Items:** it starts from what each member holds, then makes the change that gains the most, one at a time,
  while it gains 0.005. A member nothing better reaches keeps its own item. The pool is the bag's holdable
  items, and at least as many as the box holds of each, in case the bag isn't up to date. Like the sets, it
  never hands out what leaves a battle to luck (Bright Powder, Lax Incense, Quick Claw, Focus Band).
- **Levels:** first each member straight back to its own level, then half the step each time no step passes.
  So a member whose levels don't matter loses them all in one try.
- **Evolutions on a level-up:** only level evolutions with one choice, and an Everstone stops them (Tyrogue,
  Nincada and a female Burmy wait).
- **Moves:** the result's `learns` says what each new move replaces and the level that teaches it, and `skips`
  lists the ones to decline. Like the items, it never teaches a move that leaves the battle to luck (evasion,
  the foe's accuracy, one-hit KOs). The moves stage comes before the items, since an item can depend on the
  moves.
- **Left out:** the dead, members over the cap, and members whose moves, ability or item the engine can't run
  (listed in `left_out` with the reason).
- **Time:** each stage gets its share of what's left of the 5 minutes: prices 25%, members 5%, parties 25%,
  leads 5%, moves 10%, items 10%, levels 15%, check 5%. If the box's worth runs out of time, everyone is priced 100
  (`"prices": "default"`). If the screen runs out, the highest levels go first.
- **Seeds:** fixed (7,600,000 and up), so the same box gives the same pick.

**Times** on the 7800X3D with the network, for sampler boxes with a bag of Leftovers, 2 Sitrus Berries and 3
Oran Berries. Nothing ran out of time:

| Box | Total | Prices | Parties | Items | Levels | Pick against the box's first six |
| --- | --- | --- | --- | --- | --- | --- |
| Roark, 12 members | 30 s | 14 s | 12 s | 0.2 s | 3 s | 0.999 against 0.990 |
| Gardenia, 20 | 54 s | 19 s | 19 s | 3 s | 9 s | 0.962 against 0.361, 30 level-ups |
| Champion, 45 | 67 s | 4 s | 41 s | 11 s | 7 s | 0.598 against 0.004, 41 level-ups |

A process with a cold Numba cache compiles inside the first stage, about 3.5 minutes. The first try did that
(after `party.py` changed the cache's source hash): 247 s, with the prices out of time. The app compiles in
its warm-up, so Step 4's button has to wait for the warm-up, as a search does.

## Step 3 results (2026-11-26)

`python -m benchmarks.party_eval gate --long` (`benchmarks/results/2026-11-26_1848_party_eval_gate.md`), 28
minutes. 27 boxes, and every arm played 64 times by the app's search. The box's worth took 11 s (at most 19)
and the picker 30 s (at most 52). No stage ran out of time.

| Arm | 8 members | 20 | 30 | all 27 | wins | deaths in a win | worth lost a battle | level-ups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the pick | 0.736 | 0.889 | 0.663 | 0.763 | 90% | 0.87 | 110 | 13.7 |
| the same six at the cap | 0.753 | 0.900 | 0.696 | 0.783 | 91% | 0.84 | 97 | 27.9 |
| the same six at their own levels | 0.504 | 0.759 | 0.603 | 0.622 | 78% | 1.39 | 189 | 0 |
| the scenario's team | 0.340 | 0.402 | 0.186 | 0.309 | 45% | 2.00 | 382 | 0 |
| random parties (the two's mean) | 0.418 | 0.388 | 0.290 | 0.365 | 52% | 2.05 | 336 | 0 |

- **The gate passed.** The pick beat the team by +0.454 ± 0.057: better in 24 boxes of 27 and worse in none (the
  other 3 are Roark's, where everything wins cleanly). It beat random parties by +0.398 ± 0.051.
- **The team is an easy bar, though.** The sampler draws a team at random, so it plays like a random party.
  Choosing alone (the pick's six at their own levels) is already +0.31 ahead of it.
- **The level-ups add +0.141 ± 0.035** over the same six at their own levels.
- **The level line costs 0.020 ± 0.008, twice the 0.01 aimed at** (decision 2). The pick uses half the cap's
  level-ups (13.7 of 27.9) and plays 0.02 lower. In 5 boxes it lost about 0.07 to 0.10 (Wake-8, Byron-8,
  Candice-8, Byron-30, Champion-30), and some of each box's difference is the 64 battles' noise.
- The picker never said to keep the team.

## Step 3 again (2026-11-26, the tighter line and decision 8)

`python -m benchmarks.party_eval gate --long` (`benchmarks/results/2026-11-26_1955_party_eval_gate.md`), 21
minutes. 9 boxes of 20 for the Gym Leaders (Elite Four Aaron 2-3 in the last split), and 16 boxes of 8 and 20
for a fight before the Gym Leader within 8 levels of the cap. Every arm was played 64 times.

| Arm | Gym Leaders: value | clean wins | before: value | clean wins | deaths in a win | level-ups |
| --- | --- | --- | --- | --- | --- | --- |
| the pick | 0.654 | 45% | 0.984 | 97% | 0.04 | 7.7 |
| the same six at their top | 0.683 | 46% | 0.988 | 98% | 0.03 | 28.1 |
| the same six at their own levels | 0.614 | 43% | 0.961 | 91% | 0.12 | 0 |
| the scenario's team | 0.300 | 20% | 0.799 | 67% | 0.51 | 0 |
| random parties | 0.187 | 5% | 0.894 | 81% | 0.33 | 0 |

The last three columns are for the fights before the Gym Leader.

- **Gym Leaders:** the pick beat the team by +0.354 ± 0.107 (7 better, 2 worse) and random parties by +0.467:
  PASS. The level line still costs 0.029 ± 0.013 (5.1 level-ups against the cap's 8.7), no change that 9 boxes
  can show from 0.020 ± 0.008 at 0.005.
- **Before the Gym Leader:** +0.185 ± 0.069 over the team (10 better, none worse): PASS. +0.090 ± 0.038 over
  random parties: just under the +0.1 bar, since random parties already play 0.89 in these fights. No arm
  ended a battle over the cap. These boxes hardly tested that, though: the sampler's members sit near the
  trainer's level, well under the cap, and only 3 were kept back.
- **Wake's Gym Leader:** the pick played 0.40, against 0.60 for the same six at their own levels. Empoleon
  learned Yawn in place of Scald. The moves and items stages keep the best of dozens of short searches on 2
  seeds, so a "gain" can be noise.
- **The clean test is stricter than the battles:** the picker's own check called 7 of 16 picks clean, while
  97% of their battles were clean wins. The estimate expects more deaths than happen (0.05 to 0.6 in a win).
  In the other 9 boxes it fell back to the Gym Leader's rule and gave level-ups that weren't needed:
  Gardenia-8 got 26, though the same six won cleanly 98% of the time at their own levels.

## Step 3b results (2026-11-26, fixes 1 and 2)

`python -m benchmarks.party_eval gate --long` (`benchmarks/results/2026-11-26_2054_party_eval_gate.md`), 22
minutes, 33 boxes. The new kind: 8 boxes before the Gym Leader raised to 0 to 2 levels under the cap.

| | Gym Leaders | Before the Gym Leader | Before, near the cap |
| --- | --- | --- | --- |
| pick - team | +0.335 ± 0.108 | +0.172 ± 0.069 | +0.007 ± 0.004 |
| the pick's clean wins | 42% | 93% | 100% |
| deaths in a win | 1.28 | 0.08 | 0.00 |
| level-ups: the pick, at its top | 5.7, 8.7 | 1.6, 27.9 | 0, 1.4 |
| what the level rule costs | -0.040 ± 0.014 | -0.016 ± 0.008 | 0.000 |
| battles with one over the cap: pick, team | – | 0%, 0% | 3%, 37% |

- **Fix 2 did its job before the Gym Leader.** Level-ups fell from 7.7 to 1.6 (Gardenia-8's from 26 to 4). The
  price: clean wins went from 97% to 93% and deaths in a win from 0.04 to 0.08.
- **The kept-back rule works:** 28 members kept back in the near-cap boxes, and 2 brought with a warning. 3% of
  the pick's battles ended with a member over the cap, against 37% of the team's.
- **Fix 1 didn't stop Wake's Yawn.** The 1,000-iteration search confirmed it too, and Empoleon went from 41 to
  44 to learn it. Played, the pick scored 0.29, against 0.57 with Scald at 41. So the network misjudges that
  change; it isn't the short search's noise.
- **Gym Leaders:** the level line still costs 0.040, and the level-ups add nothing measurable over the same six
  at their own levels (-0.000 ± 0.064). One level is about the battles' noise, and the estimates see half of
  it.

## Step 3c results (2026-11-26, the logic)

`python -m benchmarks.party_eval gate --long --reuse benchmarks/results/2026-11-26_2054_party_eval_gate.json`
(`2026-11-26_2104_party_eval_gate.md`), 8 minutes: the same 33 boxes, with only the logic's pick played.

| | Gym Leaders | Before the Gym Leader | Before, near the cap |
| --- | --- | --- | --- |
| pick with logic - pick | +0.040 ± 0.022 (4 better, 1 worse) | -0.000 ± 0.001 | 0.000 |
| deaths in a win: pick, with logic | 1.28, 1.14 | 0.08, 0.08 | 0, 0 |
| level-ups: pick, with logic | 5.7, 5.3 | 1.6, 1.2 | 0, 0 |
| the picker's time (median) | 24 s, 22 s with logic | | |

- **It helps where the fight is hard** and changes nothing where it's already won cleanly. The gain comes from
  other parties and leads: Fantina's box swapped Delcatty for Seaking and led with Lanturn (0.70 to 0.87), and
  Maylene's led with Alakazam with a Focus Sash, since it beats her whole team (0.59 to 0.72). No pick used a
  combo.
- **The guard didn't stop Wake's Yawn.** It only refuses a change that loses a won duel, and Empoleon won none
  even with Scald, which Wake's Water types resist.
- Measured as a whole, not part by part.
- So the logic is now on by default (`best_party(..., logic=True)`).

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
- **Big boxes late in a run** (40 to 60 members): stage 1 has to cut hard. Step 1b measured up to 45; 60 is
  untested. Their prices are rougher too: with 60 members, each one sits in only 3 of a fight's 60 sub-battles.
- **Levels in Step 1b:** the parties played at the levels the sampler drew, while stage 2 scores them at the cap.
- **Double battles** aren't supported, so their trainers are refused, as in Analyze.

## Rules that hold

- The battle search stays single-threaded and its settings don't change. The picker only calls it.
- Nothing in `Engine/` changes.
- Work done before the battle stays fast, on a weaker PC too.
