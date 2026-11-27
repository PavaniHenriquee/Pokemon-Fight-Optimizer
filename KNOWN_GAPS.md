# Known gaps (not done yet)

## Trainer AI

- AI, where Pokemow and [pp] `trainer_ai/script.s` differ and the engine follows one of them (checked with
  Pokemow's data files):
  - Expert Haze (19 trainers) follows [pp]: 206/256 of +3, and the low side reads accuracy. Pokemow says 50/256
    of +3 and reads evasion on both sides.
  - Expert Power Swap / Guard Swap (1 trainer) follow [pp]'s branches; Pokemow sums both gaps capped at 4, which
    gives one more point in a few cases (gaps 2-3 and 2-3).
  - Expert Snatch (1 trainer) follows Pokemow: slower, target at 25% or less with no Recover / Defense
    Curl seen is 26/256 of +1 and ends. [pp] `Expert_Snatch_TryScorePlus1` sends the other 230/256 on to the
    226/256 roll of -2.
  - Into my Wonder Guard the engine gives -12 to every damaging move (Pokemow `Check_WonderGuard`). [pp]
    `Basic_Main` skips its immunity and ability checks for a move `FlagMoveDamageScore` doesn't compare (data
    power 1 or `sNoDamageCalcMoveEffects`): Superpower, the recharge and charge moves, Counter and the rest of
    `Basic_CheckNonStandardDamageOrChargeTurn` get -10 there, Guillotine and Sheer Cold 0
    (`Basic_CheckOHKOWouldFail` has no Wonder Guard check).
  - Natural Gift's berry type reaches the absorb checks (Pokemow `Check_VariableType`, 1 trainer); [pp]
    `LOAD_MOVE_TYPE` reads the data type.
  - `sub_after_death` phase 1 follows Pokemow's switching page (the party sorted by type score, each one then
    checked for a super-effective move), so a Pokemon whose type score is 0 (both its types immune, a Normal
    type with Crunch into a Ghost) is picked if no other has one. [pp] `BattleAI_PostKOSwitchIn` stage 1 never
    picks a score of 0 (`maxScore < score`) and goes on to stage 2.
- AI: `post_ko_damage` (`sub_after_death` phase 2) floors each type multiplier; [pp] `ApplyTypeMultiplier` uses
  `BattleSystem_Divide` (at least 1). It reads the data power, so a Charge / Technician / item boost counts but
  nothing a battle script sets (`powerMultiplier`).
- AI: `ai_move_damage` doubles Gust / Earthquake / Surf into a semi-invulnerable target and `ai_move_view`
  gives Weather Ball its weather type and double power. Pokemow's Damage section lists both as ignored by the
  AI's damage calc ("damage calculation omits adjusting the type of Weather Ball"), like Stomp into Minimize and
  the Rollout / Fury Cutter streaks, which the engine does ignore.
- AI flags: the engine gives every trainer Basic + Evaluate Attack + Expert; vanilla [pp]
  (`res/trainers/data`) gives the Route 201 rival PRIORITIZE_EXTREMES instead of Expert and route
  trainers like Youngster Austin Basic only; RP's flags are unknown (ROM not read). Working
  assumption until the tool proves it wrong: RP keeps those 3 flags for every trainer, no more, no
  less. That's an educated guess: another Drayano hack's repo does exactly that, for simplicity
  and consistency.

## Engine mechanics

- The confusion self-hit has no weather, so Flower Gift's sun boost doesn't reach it
  (`early_returns` has no field state).
- Metal Burst called by Metronome or Copycat always fails: whether the turn records damage is decided from the
  selected move (`action`'s `record_phy` / `record_sp`), so the caller's turn records nothing. [pp] records
  `lastDamageTaken` on every hit.
- Substitute: a failed Substitute keeps its Metronome item count (like the status moves above).
- Metronome item: a status move that fails inside `calculate_effects` (Thunder Wave on a statused
  foe, a stat move at ±6) doesn't give its count back; [pp] does (MOVE_STATUS_FAILED).
- Accuracy stages are netted with exact thirds; [pp] `HitRateByStage` is a rounded table (differs
  at -5, -4, +2, +4, +5), [SD gen4] applies accuracy and evasion separately.
- Reckless runs last in `base_power_ability`; its [pp] spot wasn't found (not in `battle_lib.c`).
  Rounding only.
- The weather is read once per move execution, so a Cloud Nine holder fainting mid-move keeps it
  off for the rest of that move ([pp] checks live).
- Natural Gift (`natural_gift`) writes the berry's type and power into the move slot itself, not a copy, so
  after it the slot keeps them (the move fails without a berry, but the AI and the rollout read the slot).
  Unconfirmed as a bug.
- Truant and Slow Start gained from Role Play, Skill Swap or Trace follow the holder's `TURNS_ACTIVE`. [pp]
  sets the Truant turn to `totalTurns & 1` and restarts Slow Start's five turns (`subscript_copy_ability`,
  `subscript_exchange_abilities`). Both read `TURNS_ACTIVE`, which Fake Out and the AI's first-turn checks
  also use, so it needs its own slot.
- A Castform that loses Forecast (Gastro Acid, Skill Swap) keeps its weather type until it switches out.
  [pp]'s form check wasn't read for that case.
- Role Play and Skill Swap don't move `AB_KNOWN`: after a swap the AI is told my new ability
  (`Field.AI_KNOWS`), but a Role Play of mine tells it nothing. [pp] `BattleAI_SetAbility` wasn't read for them.
- Worry Seed doesn't fail on a Griseous Orb holder ([pp] `subscript_give_target_insomnia`).
- Conversion 2 follows [SD] gen4 (the foe's last used move, a miss included). [pp] takes the last move that
  successfully targeted the user and fails while its user is locked into a multi-turn move.
- Unverified: an absorbed move ends an Uproar like any immune target; the "Soundproof user can't
  use a sound move on its own side" rule isn't in [pp] `TriggerImmunityAbility`.
- Thrash's fatigue confusion: Own Tempo always stops it. [pp] `subscript_confuse` checks it with
  `CheckIgnorableAbility`, so an end-of-turn Mold Breaker "attacker" (a stale `battleCtx->attacker`) would let
  it through.
- Whether RP's ROM lets Soundproof block Disarming Voice is unknown (the engine says yes).
- Custap is eaten when the turn order is set, not when its holder moves: a holder KO'd first by a higher
  priority move loses it ([pp] keeps it), and its slot's Recycle item follows.
- Choice lock: [pp] also clears the lock of a Pokemon hit while holding no choice item; the engine keeps it
  stored (it does nothing without a choice item) until a choice item comes back, which only Trick can do.
- Mimic follows [SD] gen4 (the target's last used move, a miss included). [pp] `movePrevByBattler` is cleared
  when the move failed, so its Mimic fails after a miss.
- Mimic, Sketch, Transform:
  - Sketch's new move isn't written to `box.json`, it only lasts the battle.
  - `node_key` has one bit for "a slot was replaced", not which move my Mimic copied.
  - A Disable on a replaced slot ends at once ([pp] lets its counter run on a move that is gone). Transform also
    ends an Encore at once ([pp] ends it when the encored Pokemon next moves).
  - Transform copies the target's current types; [SD] gives a Roosting target's own types back.
  - A copied ability starts like a switch-in ([pp] clears the announced flags); what [SD] gen4 does wasn't found.
  - Transform doesn't touch `AB_KNOWN` or the AI's knowledge of my ability (like Role Play above).
  - A transformed Pokemon that faints stays in the target's shape in the array (`reset_switch_out` doesn't run
    on a faint). The serializer names it by `ORIG_ID`; `backend/main.py`'s PP and death rows still read `Pok.ID`.
  - Continue's foe PP guess (`backend/main.py`) finds the slot by the last move's id, which a Mimic changed.
  - A mimicked Charge doesn't keep the Charge boost rule (`_clear_charge` reads the replaced slot).
- Sleep Talk goes by [SD]'s `nosleeptalk` flag, so it never calls Nature Power; [pp] `Move_IsInvoker` leaves
  Nature Power out, so its Sleep Talk can.
- Uproar: a Soundproof Pokemon still falls asleep during one, Rest included (`sleep_blocked`, [pp]
  `subscript_rest`, CHECK_STATUS_STATE_SLEEP); [SD gen4]'s uproar stops every sleep.
- Called moves under Gravity or Heal Block fail ([SD] onModifyMove, my call). [pp] `Move_CanBeMetronomed`
  rerolls Metronome's pick instead and fails Copycat.
- Me First follows [SD] gen4: the x1.5 lasts the turn, its fail list has Metal Burst, and a status move is
  told by its category. [pp] `CalcMoveDamage`'s `meFirstTurnNumber` keeps the boost for a called charge move's
  release turn, and for the next turn's hit when the copied move never reached the damage calc (a miss, Protect).
  [pp] `sCannotMeFirstMoves` leaves Metal Burst out and tests `power != 0`.
- Dream Eater runs `drain`, so a Liquid Ooze target hurts it; [pp] `subscript_dream_eater` has no Liquid Ooze
  check and heals.
- Metronome item: a failed Trick, Switcheroo or Embargo keeps its count, like the status moves above ([pp] gives
  it back on MOVE_STATUS_FAILED). A failed Fling gives it back.
- Chatter confuses at [SD gen4]'s 31% whenever a Chatot uses it. [pp] reads the recorded cry's volume (1%, 11% or
  31%, 1% with no valid recording, `BtlCmd_CheckChatterActivation`).
- Scald: which [pp] effect RP gives it is unknown (ROM not read). No AI branch reads the burn-hit effects yet.
- Wild Charge, Cut and Strength: which [pp] effect RP gives them is unknown too. The AI goes by their data:
  recoil, high crit, and no branch for Strength's Attack raise (like Meteor Mash).
- The AI's U-turn or Baton Pass replacement that faints to the hazards mid-turn stays in until the end of the
  turn: my slower move goes into it and fails. What [pp] does there wasn't checked.
- My U-turn: `_after_move_items` runs while the user is still in, before my pick (like Baton Pass). [pp] switches
  it out inside `subscript_attack_then_switch_out`, so a status berry can fire a step early here.
- Magic Coat / Snatch: a called move (Metronome, Copycat...) can be bounced or snatched ([SD]); [pp] has
  `SYSCTL_SKIP_STOLEN_CHECK` and whether a called move sets it wasn't traced. A stolen move keeps the original
  user's Metronome item count (not checked in [pp]). The rollout scores both moves as plain status moves.
- Exp (`Engine/experience.py`): a level-up learns no move (a choice in the game), and its friendship gain
  ([pp] FRIENDSHIP_EVENT_LEVEL_UP) isn't applied, so Return / Frustration keep their power. A traded Pokemon's
  x1.5 / x1.7 isn't there (the box doesn't know the OT). Exp. Share and Lucky Egg read the item the Pokemon
  holds in the battle, [pp] reads the party's (a knocked-off or Tricked one still counts there).

## Items

- Not handled: Covet / Thief, Knock Off and Trick failing on a defender whose Quick Claw or Custap activated this
  turn ([pp] `BtlCmd_TryStealItem`, `subscript_knock_off`, `subscript_exchange_items`).
- Knock Off's Sticky Hold check reads the attacker's Mold Breaker directly, not through `ignorable_ability`.
- [pp] skips Trace for a Griseous Orb holder (unreachable, only Giratina can hold it).
- Two actives both holding Lagging Tail / Full Incense: [pp] lets the slower go first, the engine goes by speed
  (Showdown). Unreachable, only my side can have them.
- Switcheroo and Embargo also fail on a target whose Quick Claw or Custap activated this turn in [pp]
  (`subscript_exchange_items`, `subscript_embargo_start`); not handled, like Covet / Thief, Knock Off and Trick.
- Sticky Hold stopping Covet, Thief, Bug Bite or Pluck doesn't reveal the ability; [pp]'s "made ineffective"
  message names it (`subscript_steal_item`, `subscript_pluck`). Trick and Switcheroo reveal it.
- Fling: Shield Dust blocks the flung status or flinch as a secondary effect ([SD]); [pp]'s side-effect path for
  the fling scripts wasn't checked. A flung confusion berry only confuses a target below max HP (the held
  berry's rule); [SD] confuses at full HP too. A flung Leppa takes the move missing the most PP ([pp], like
  Bug Bite); [SD] gen4 takes the first one at 0 PP.

## MoveDB and tests

- MoveDB flags from after Gen IV (`DataBase/add_moves.py --check` listed them; it was removed in ecd4903, MoveDB is edited by hand now): Absorb and Mega
  Drain have `heal`; Roar has no `protect`.
- `DamageSources.MAGIC_COAT` (MoveDB `"damage": "magic_coat"`) is Mirror Coat's, not the move Magic Coat's.
- MoveDB: Earthquake's flag is spelled `nonsky`, every other move's `non_sky`. Nothing reads it yet.
- `battle_driver.py`'s `_blocked` (the independent `legal_actions`) has Gravity but not Heal Block; no scenario
  gives my side a healing move under Heal Block yet.
- MoveDB order: Nightmare sits before Night Shade in MoveDB.json (`MoveName` has them in order). `add_moves`
  leaves existing lines alone, so a new move next to them lands a step off (Night Slash went before Nightmare).
- MoveDB: Cut's `crit_ratio`, Strength's Attack raise and Hurricane's missing confusion are hand edits (RP effect
  changes, which `add_moves` only prints), so `add_moves --check` should list all three as different. Not run to
  confirm.
- Tests that seed Metronome (`test_choice_item_locks_metronome_into_itself`, the `move_calling` golden scenario)
  call a different move each time `METRONOME_POOL` grows, so a MoveDB batch can move them.
- `Models/battlefield.py` (`Battlefield`) isn't used anywhere, and its `to_np` writes Trick Room and its turns at
  indices 5 and 6, which aren't today's `Field` layout. Left alone.

## Search, Continue and Analyze

- Search: in the death phase `node_key` leaves out my whole side, my side conditions included, so a Future Sight
  the foe set on my side this turn doesn't split nodes there (nor Spikes / Toxic Spikes it set). Rare: my active
  has to faint the same turn.
- Search: the rollout (`status_move_blocked`) doesn't see the stat-stage fails (`stage_move_fails`: Belly Drum at half
  HP or less or at +6, Acupressure with every stat at +6 or behind its Substitute, Captivate on Oblivious, the same
  gender or genderless; `confuse_boost_fails`: Swagger / Flatter at +6 on a confused foe), so it weighs them at 1.
  `stage_move_fails` reveals Oblivious, so the rollout would need a version without the reveal.
- Search: the rollout (`sleep_move_fails`) sees Sleep Talk fail only while awake, not asleep with nothing it can
  call (a choice lock, Encore, only uncallable moves, `sleep_talk_move`), so it weighs those at 1.
- Search: the rollout's quick type check (`rollout_pref`) uses `gravity_types`, so it misses Ingrain grounding a
  Flying type (Iron Ball and Gravity reach it).
- Search: the rollout (`rollout_pref`) doesn't weigh Jump Kick / High Jump Kick's crash on a move that could
  miss or hit an immune target (a Ghost: no damage and no crash in [pp]).
- Search: the rollout's damage estimate (`mcts_eval.py`) sees Present at power 0 and Triple Kick / Beat Up as one
  10-power hit, only its move weights are off.
- Search: the rollout (`rollout_pref`) runs `calculate_damage` on Super Fang, Endeavor and Metal Burst like on
  any power-0 move, so it never sees their KO, and a super effective Metal Burst (Steel) gets the bonus
  weight even when it would fail moving first.
- Search: the rollout (`rollout_pref`) weighs Payback, Revenge and Avalanche at their base power, and Sucker
  Punch and Focus Punch as if they always hit: it doesn't see the doubling or the fail (a status move
  picked, a hit before Focus Punch). Only its move weights are off.
- Search: the rollout weighs Trick Room at 1 like any status move, also when it's up and helps me (a second
  one ends it). `field_move_fails` only catches Tailwind already up.
- Search: the rollout doesn't see Baton Pass or Healing Wish fail on my last Pokemon, both are weighed like
  any status move.
- Search: `node_key` sees a rampage only through `LOCKED_MOVE`, not `RAMPAGE_TURNS`, so 2 turns left and 1
  left (confusion this turn) share a node.
- Leppa on the foe (only through a Covet on my Leppa holder) gives back PP that Continue's foe PP arithmetic
  doesn't see.
- Continue's Foe PP after Spite: the suggested move is the one the foe used that turn, so when my Spite moved
  first (it hit the move before) the 4 PP land on the wrong move until edited. A Spite Metronome calls isn't seen.
- Search: since decision 5's new cost (2026-11-19), a win where a high-worth Pokemon dies can score below an
  unfinished battle at the depth cap: about 0.10 for a 243 ace (the 0.05 floor from about 258 on), against up
  to 0.35 for `evaluate_terminal`'s HP heuristic. The search could then prefer a line that doesn't finish over
  a win that loses the ace. Not measured.
- Search: `ROOT_C` costs wins at very low budgets: Roark weak at 200 iterations wins 2.1%, against 8.7% with
  a root `c` of 0.3. The app runs at least 30,000 unless stopped by hand
  (`docs/NN_LOG.md`, Step 1a).
- Search: `prune_dominated`'s 0.88 is hand-set too. Nothing has pointed at it yet. The stop rule's 30,000 visits
  (`CONVERGED_VISITS`, `backend/main.py`) comes from one measurement, the benchmark fights on two seeds.
- Search: the stop rule fires early when the best path is short. Roark good at 4 against 2 stops at 42,500
  iterations with the best move's win chance 2.2 points under its value at 300,000.
- Search: `benchmarks/search.py` still times the old rule (5,000 visits, 350,000 iterations at most), so its
  `converged_s` isn't the app's anymore.
- Search: `mcts_loop` (benchmarks, `python main.py`) prunes every 500 iterations, the backend every 2500,
  so full-battle numbers prune sooner than the app. Low `c` values could score a bit differently there.
- Search: at the first turn of Roark weak and Barry 2-P the stop rule never fires, also with the policy
  (2026-11-25, 600,000 iterations, about 55-75 s), so the app runs until I pick an outcome, press Stop or the
  memory reserve is reached. "Settled" shows at about 220,000 (Roark weak) and 150,000 (Barry 2-P). With
  rollouts Roark weak's top action had 12% of the visits, with the policy 91% at 300,000.
- Search: the win % and deaths on the Best card are too careful, at the "Settled" label 3.4 points low and 0.15 deaths
  per win too many against played battles, and 3.0 and 0.14 at 300,000 iterations (`docs/NN_MEASUREMENTS.md`,
  2026-11-25). Most off at 40-80%. The cause isn't measured, and the other moves' numbers rest on about 100 visits each.
- Search: "Settled" (`SettledPick`) can come before a late change of pick: one of the 420 checked runs, Extra-Candice-1112,
  lost 0.02 or more. The label goes away when that happens.
- Search: the memory reserve is only read on Windows (`Utils/memory.py`). Anywhere else a search with no stop
  rule hit has no ceiling.
- Auto-continue: the path before the picked outcome is gone, like after Continue from here, so a wrong click
  can't be taken back.
- Continue from here: only the foe's PP follows every step of the path. Everything else comes from the node's
  snapshot, or its parent's when the last step runs again, so it keeps that visit's history for the earlier steps: my
  own PP (a flinch doesn't show in `node_key`) and hidden counters. If the last step's re-run misses its 100 ms, the
  foe's last move and my `MIRROR_MOVE` stay the snapshot's visit's too.
- Search: Struggle as a regular move crashes the search after 2 iterations with `IndexError: tuple index out of
  range` in `rollout_arr`, cause not traced. The same party without it runs fine. `/pokemon-data` leaves it out, so
  the move lists don't offer it, and only a box entry already saved with it can reach this.
- Search: once (2026-11-14, installed app) a search started by Continue stopped answering: no
  iterations, Stop and Continue unanswered, no error, memory growing, the process still up. Cause unknown.
  The app now records each search (`prev_search.npz` after a restart) for `python -m backend.replay_search`.
- Search: `node_key` doesn't see levels or exp. Outcomes of one action that differ only in who gained exp
  (not in a KO, the foe's slot or HP) would share a node.
- Analyze: on a death node my fainted active isn't on the plate or the bench strip, so its "+N" and evolution
  aren't shown there.
- Analyze: while a search runs, an outcome's "after this move" share can read a little over 100% (100.2% seen on
  2026-11-25, a row with one outcome). The tree is serialized while the search thread changes it, so the row's total
  (`_opp_move_rows`, `backend/serializer.py`) and the outcome's own count (`_opp_move_counts`) are read moments
  apart. A stopped search shouldn't show it (not checked).

## Worth

- Worth: Gate W1's worth 100 arm won 0.925 on 2026-11-19, against 0.963 on 2026-11-16 (outside the new run's
  CI). Not looked into (`docs/WORTH_LOG.md`, Step 5).
- Worth: `Models/idx_const.py`'s comment on `DEFAULT_WORTH` still says a death at worth 100 "costs today's 0.10";
  since decision 5's new cost (2026-11-19) it costs 0.33 on top of the 0.10 step.
- Worth, the rollout way (`worth` without `net`: the benchmarks and Gate W1): a party's first computation takes
  11 to 41 minutes on the 7800X3D (`docs/WORTH_TABLE.md`'s mean per split, 2026-11-23; the Champion split's
  about 2), about 45 for the README's Roark party. The app uses the network since 2026-11-25: about 13 s for
  that party, about 1 s from the cache (`docs/WORTH_LOG.md`, "Worth with the network").
- Worth with the network had no gate (your call, 2026-11-25): Gate W1's positions and arena weren't played with
  its worths. It was measured against played-out sub-battles and today's worths only. `benchmarks/worth_gate.py`
  calls `worth` without `net`, so it still measures the rollout way.
- Worth with the network: `D_REF_NET` (`SearchEngine/worth.py`) was measured with `loop_gen3_policy`. A new
  network needs it measured again (`docs/NN_PLAN.md`, Shipping); until then its worths can sit on another scale.
- Worth: the progress counter (`worth`, `SearchEngine/worth.py`) counts a member's set at a later split as one
  step, but that step plays its judge battles and the item and support checks play more sub-battles, so the bar
  stalls for minutes and then jumps (1,603 to 1,607 of 2,928 in 2 minutes, then 2,592 4 minutes later). Only
  the rollout way: with the network the sets are table lookups and the checks take under a second a split.
- Worth: the noise floor. A member's effect in a fight is a difference of two means over about 30 sub-battles
  each, and `max(0, effect)` keeps the positive half, so a member that doesn't matter still gets a small
  positive worth over 48 fights. Gate W1 didn't measure it on its own (26 of its 141 members landed under 10,
  2026-11-19).
- Worth's coverage move choice (`choose_moves`) scores damage only. Since Step 4b it is only the set search's
  start set, and the projection without foes; the set search judges by MCTS-played battles.
- Worth: pair effects rest on about 12 sub-battles per group of a fight, so a single fight's pair is noisy;
  only the weighted sum over the run is shown.
- Worth: a party that loses every sub-battle of a fight gets about 0 from it for every member (Gate W1's
  Champion split averaged 2 on 2026-11-19). The bench set's Champion and most Volkner teams can't win their full
  battle either, so they also pull D_REF down (0.0290 with them, kept, your call; 0.0327 without). A real party
  that can't beat a later boss yet, because it's underleveled now, gets nothing from that boss's fight. With the
  network (2026-11-25) Gate W1's Champion-split members read more (Salamence 13 to 243): it tells apart fights
  that rollouts lose every time.
- Worth: a sub-battle's value (one 3000-iteration search's root value) is well below what the search gets by
  playing it out. Cynthia 1-3's 60 sub-battles (2026-11-19): a strong level-78 team 0.43, played out at 1 s per
  decision 0.83 (60 of 60 won); bench team cost-Champion-002 0.005, played out 0.06 (6 of 60 won). The root
  value is about what a greedy player gets (0.43). Near 0 it flattens every member's effect. Not measured on
  early splits, so whether D_REF's one scale fits every split is open. The network's 50-iteration search is
  closer (2026-11-25, 108 sub-battles: 0.25 on average against 0.36 played out, rollouts 0.12).
- Worth / Gate W1: the bench set's cost sample is drawn for the network's data, not like a player's team. 15% of
  slots are unevolved species from all of PkDB, an evolution is skipped 10% of the time, a held item ignores its
  holder (Power Weight, which only halves Speed without EVs; Metal Powder and Quick Powder off Ditto; Adamant Orb
  off Dialga; Choice Specs on four status moves), a team's level follows the drawn trainer rather than its
  split's bosses, and a two-member team plays 1v3 sub-battles. The Champion split's 4 teams (worth 2 on average)
  are all of that; a strong team from the same first Victory Road trainer gets 25 to 400 at levels 64-78.
- Worth: Gate W1's progress lines don't show while it runs when the output is piped through `grep` (it
  buffers); use `grep --line-buffered`.
- Worth's estimate item choice (`choose_items`) is no longer called by `worth()` since Step 4b; it stays for
  `project(party, split, foes)`. The current split's fights keep the party's real items.
- Worth sets (Step 4b, `SearchEngine/sets.py`), the rollout way only (the app takes a row as it is since
  2026-11-25): with the table built, a cold Compute judges each member's row sets for every later split, 2-60 s each on the 7800X3D (two members measured, 2026-11-18), about 4 minutes a
  member from an early split on top of the sub-battles. A member with no row (one that evolves past what its
  split's cap allows, say over-leveled) still runs the full set search, about 1-10 minutes each. A fresh table
  build took 154 CPU-hours (19 hours on 8 workers); `--redo` replays it from the trial log instead (the
  2026-11-18/19 redo: 29 CPU-hours, about 4 hours on 8 workers).
- Worth sets: `--redo` replays scores the trial log keeps to 4 decimals, so a near tie can take another path than
  a fresh build would. A redo seeds each row with its line's judged sets (`build_row(seeds=)`), so another path
  can't leave a row below a set it had; a fresh build has no seeds, and the greedy search can end on a lower
  peak after a rule change (Lanturn and Lucario did in the redo before seeds).
- Worth sets: the luck list (`packages.LUCK_MOVES`) leaves Swagger, Flatter, Confuse Ray, Attract and
  low-accuracy sleep (Hypnosis, Sing, Grass Whistle) in, and a row's ability can still be Sand Veil or Snow
  Cloak. Damaging moves that may lower accuracy (Mud-Slap, Muddy Water) stay too. (your call, 2026-11-18: they
  stay; 348 of the first build's best sets had one, Swagger 147.) Items that add a chance but never cost one,
  a critical hit or a flinch (Scope Lens, Razor Claw, King's Rock, Razor Fang), stay; Quick Claw and Focus
  Band are out.
- Worth sets: nothing reads the trial log's rounds yet: what a package adds across species (by ability,
  physical / special, split) and the pruning of the lists it was kept for aren't done.
- Worth / MCTS (measured 2026-11-17, 180 played-out 3v3 battles of later splits, same seeds): rollout MCTS
  switches on 11.4% of decisions with my active standing at 3000 iterations and 11.5% at 30000, and out of a
  Choice lock 30% of the time at both. 30000 won 60.6% against 53.9% (30 battles gained, 18 lost). In the item
  check's sub-battles a Choice set led its other-item set by +0.029 at 3000 and +0.050 at 30000, the verdict the
  same for 49 of 50 rows. So switching isn't under-searched; the 10x win gain is only the search's general strength.
- Worth sets: judge noise. The sets just behind the best are often within 0.03 of it (scores 0 to 2, 3 seeds
  per target), and `min_gain` is 0.01, so filler moves (Captivate, Swagger, Rock Climb, Cut) and items with
  little effect (Chesto Berry with no Rest, King's Rock) come out of luck. Facade got picked without a status
  orb or Guts' boost.
- Worth sets: a table row carries no nature or IV conditions (the plan's breakpoint ranges). Rows are judged at
  Hardy and IVs 15. The rollout way re-judges a row's shortlist with the real member; the app (since
  2026-11-25, `table_set`) takes the row's best set as it is, so a member whose nature or IVs favour another of
  the row's sets still gets the best one.
- Worth sets: before Wake's split a row's set with a level-up move the member has forgotten is dropped. When
  none survive, the rollout way runs the full search and the app (since 2026-11-25) keeps the projected moves.
  The same when every entry needs an item the run lacks, though its moves alone could still be used: 56 of 543
  (member, split) on Gate W1's teams kept their projected moves.
- Worth sets: before Wake's split `choose_set` also tries the member's own moves the table's pool lacks (an egg
  move, a TM it already knows) in its best set. `table_set`, the app's since 2026-11-25, doesn't, so such a move
  counts only when the row has it.
- Worth sets: a one-copy item taken by another member leaves the loser its best judged set with another item;
  with none judged it keeps its moves and holds nothing, not a re-searched set.
- Worth sets: the item check compares only one other item, its moves as judged with that item, on 12
  sub-battles of the main fight. A row's other items can be ones that change nothing (tied with no item).
- Worth sets: chains pair a boss's team in its order (1-2, 3-4, 5-6), so a foe always meets me second or
  always first.
- Worth sets: support sets are judged on the split's main fight only (12 sub-battles with the member), and they
  replace the least worth moves. A set with no worths keeps its moves in name order instead: since 2026-11-18
  only a set the item sharing or the item check gave other moves (`sets._take`), since a table set other than
  the row's best gets its worths judged with the member.
- Worth sets: Transform is on no list the search tries, so the first build gave Ditto's 9 rows no moves. The
  free-slot rule (2026-11-18) tries it; the app judges a real Ditto's own Transform next to the row anyway.
  Since the redo 8 rows have Transform. Wake's still had none: there Transform judges 0.019-0.043 against
  Struggle with Metal Powder's 0.056, since Wake's three heavy chains knock Ditto out right after it transforms.
  Since the full-set rule (2026-11-19) all 9 rows are Transform, Wake's with Wide Lens at 0.058.
- Worth sets: the judge's MCTS misuses a fourth move in some rows. Before the full-set rule (2026-11-19) 14
  rows whose first-build best had 4 moves had 3, because the set without its weakest move judged over 0.01
  higher and no fill won it back: Rotom at Wake (Choice Scarf) by 0.10, Ariados at Wake by 0.085, Swellow at
  Byron (Choice Band) by 0.067, likely a Choice lock into a weak move. Now every set is full (only Ditto's
  Transform and Fake Out + Last Resort are shorter): the 158 rows with a short set were rebuilt, 93 the same,
  15 up, 50 down, mostly Burmy, Wurmple and Combee (under 0.12) with a do-nothing fourth move (Splash, String
  Shot, Snore, Sweet Scent). Biggest drops: Wobbuffet at Wake 0.755 to 0.621, Swellow at Byron 0.683 to 0.616.
  The scores still carry the judge's misplay of that move.
- Worth sets: Step 4b's files (`sets.py`, `set_table.py`, `packages.py`, `tests/test_sets.py`) have lines over
  pylint's 110 characters, most from before 2026-11-18.
- Worth: the cache key doesn't include the engine. After an engine or search change, bump
  `CACHE_VERSION` (`SearchEngine/worth.py`) or delete `worth_cache.json`.
- App (NN_PLAN Step 9): since 2026-11-25 the worth computation searches its sub-battles with the network
  (`NET_ITERATIONS`) and takes a later split's sets straight from `DataBase/SetTable.json` (`sets.table_set`).
  But the table's sets were judged in rollout battles (`sets._battle`). Judging them with the network means
  rebuilding the table (about 20 h on 8 workers, `docs/WORTH_PLAN.md`).

## Best party

- Best party (`SearchEngine/party.py`, `docs/PARTY_PLAN.md`): a suggested level-up only makes level evolutions
  happen ("Lv. N" with one choice for the gender). Friendship, a known move, a place or a held item at a
  level-up don't evolve it, and Nincada stays Nincada (Ninjask and Shedinja are two choices).
- Best party: only level-up moves are tried, not the Move Relearner's, TMs or tutors. And the parties are
  compared with the members' current moves, so a member whose key move comes with its level-ups can be passed
  over before the moves stage sees it.
- Best party: the box's worth with a big box is rough: with 60 members each one sits in only 3 of a fight's
  60 sub-battles. Picking from boxes of 60 wasn't measured (Step 1b went up to 45).
- Best party: Step 1b's ways were measured at the levels the sampler drew, but the picker scores parties with
  everyone at the cap.
- Best party, before the Gym Leader: each fight is judged on its own. A member's room to the cap isn't saved
  for the fights still to come before the Gym Leader, so it can be used until one more fight could take it
  over.
- Best party, before the Gym Leader: the most exp a fight can give assumes the member beats every foe alone.
  So it keeps back members that would really take only a share.
- Best party: the last split's Elite Four and Champion keep the Gym Leader's rules until they get their own
  (your call, 2026-11-26).
- Best party, the logic's duels (`SearchEngine/matchups.py`): no status moves, setup, switching or trainer
  items. Thunder's and Blizzard's sure hit in rain and hail isn't counted. A Baton Pass passes one boost
  once, and a weather or screen lasts the whole duel.
- Best party, the choices the app asks about (Step 3d): each is measured alone, with the rest of the pick as
  it is. A held-off version doesn't get its items or the other members' moves picked again, and only its
  awaited moves are tried. A doubt only looks at the hits needed, not at who moves first, and a held-off
  version's moves aren't checked for doubts.
- Best party, Apply (Step 4): the odds the pop-up shows are each choice's alone; after changing several, the
  party isn't measured again until a search runs.

## Neural network and its data

- Training: `make_model` and `make_policy train` don't keep the PC awake (`make_data`, `make_policy data` and the
  decision set do), so a chain left to run needs Windows' sleep off (`docs/NN_PLAN.md`).
- Encoder matchup (`NeuralNetwork/models.py`, `_estimate_move`): Counter, Mirror Coat and Metal Burst count 0
  (they return the foe's hit of the turn, which isn't known at the decision). Expected values elsewhere: a 2-5
  move counts 3 hits, Triple Kick all three kicks, Present its damaging rolls by their odds (the heal as 0),
  Psywave the level.
- Leaf cost (`NeuralNetwork/inference.py`): `encode` still writes each move's 68 static features, which the
  folded forward never reads (the move table already holds them per id). A leaf-only encode that skips them
  would save part of the 5.5-9 µs encode. Not done: since 2026-11-24 a leaf is 14.3 µs, 19.6 with the policy.
- Data labels (`NeuralNetwork/datagen.py`): a rollout cut off at its 100-step depth and a battle stopped at
  `MAX_DECISIONS` (300) both count as the loss class, since `evaluate_terminal` returns `win` 0 for them. None
  of Step 5's measured battles hit the cap; rollouts cut off weren't counted. Since `WORTH_PLAN.md` Step 6 the
  shard stats count battles cut off (`capped`, printed by `make_data`): drawn worths make a cut-off likelier
  (Search: a win that loses a high-worth Pokemon can score below an unfinished battle).
- Training target (`NeuralNetwork/trainset.py`, `soft_target`): a search row's `counts` are the outcomes of
  rollouts from the tree's leaves, not of search play, so they lean pessimistic. Step 6 settled it: `lam` 1.0,
  the default, leaves them out, and `make_model` refuses a lower one for a run searched by a network.
- Data rows: decisions with one valid action (a forced switch-in, Struggle) aren't stored, so the network never
  sees those states as training examples. They do appear as search leaves.
- Contested set (`NeuralNetwork/data/contested_set.json`): not checked against the training data's scenarios.
  `search_roark_1000` was drawn by sampler version 1, so its scenarios can't be redrawn by seed; an exact match
  is unlikely since version 2 adds held items. The contested filter also leaves 27% boss fights against the
  bench set's 40%, since many Roark 1 draws are hopeless.
- Who head (`WORTH_PLAN.md` Step 7): it trains on the real dead set only. The shards' `dead_counts` (the search's
  per-slot deaths through the chosen action) are stored but unused, since lam 1.0 leaves the search's counts out
  anyway, and per-slot counts can't give the likelihood of a whole set.
- Who head: within a death count, which ones die follows `prod exp(l_i)`, so two Pokemon that tend to fall together
  (or never together) aren't modeled beyond their own logits. Only matters for the value where worths differ.
- Training history (`make_model train`'s `log.json`): `train_loss` includes the who head's loss since Step 7, so
  it isn't comparable with the earlier models'. `val_ce` still is.
- `.nn_data/search_all_1000/rollouts16/` holds the 7-class rollout cache for the old Gate 1. Since Step 7 the gate
  reads `rollouts16w/`, so the old folder is unused (not deleted).
- Loop (`loop.add_measurement`): a generation's row goes at the end of `docs/NN_MEASUREMENTS.md`, not under its
  table, so a section added after the table would get the next rows. `--redecide` run twice adds each
  generation's row twice.
- Decision set (`NeuralNetwork/decisions.py`, NN_PLAN Step 10a): turn decisions only, not who to send in after a
  faint. Its references are the same network and UCB search, so they're self-consistent, not the true best action.
- Loop arena cache: a model's file is written when a group of models has played all its missing scenarios, so a
  killed arena loses that group's battles (up to about an hour), not the ones cached before.
- Contested extra set (`NeuralNetwork/data/contested_extra.json`, NN_PLAN 8f): 20 MB with `indent=1` like the
  contested set (5 MB), so a commit adds 20 MB to the repository. Like the contested set, scenarios are left out
  by comparing whole scenarios, worths included.
- Inference scratch (`NeuralNetwork/inference.py`): since the 2026-11-22 fix, `leaf_value` and `network_outputs` keep
  the e_k sums in their own float64 array (in float32 a set of five could weigh 0 and divide by zero), so
  `value_scratch`'s fourth slice (CLASSES floats in VALUE_SCRATCH) is unused. The test covers `outcome_value`;
  that the leaf path's `e` is float64 was checked by replaying the crashing shard, not by a test.
- Data: `EncounterDB.json`'s evolution text spells "Use Thunderstone" and "Use Electrizer", where ItemDB and
  `ItemLocationDB.json` have Thunder Stone and Electirizer. `NeuralNetwork/data/availability.json`'s
  `item_spelling` maps them for the sampler.
- Sampler (`NeuralNetwork/scenarios.py`): tutor moves aren't gated by split, Tyrogue's Atk/Def rule is ignored (each Hitmon
  equally likely), and a location is one split as a whole, so areas behind Strength or Rock Climb (parts of
  Mt. Coronet) open with the rest of it.
- Sampler held items: berries come from the trees' starting berries, the three daily NPCs and the Veilstone
  Department Store. Replanting isn't counted, so the pinch berries (Liechi, Salac and the rest) and the berries
  only Amity Square or Pal Park give never come up for my side. A static encounter's held item (one theft)
  isn't counted, only wild slots'. Pickup counts for the whole party once a Pickup species is caught, at any
  level the split's levels reach.
- Sampler set teams (`scenarios.table_set`, `WORTH_PLAN.md` Step 6): in the Roark split only 32-37% of a set
  team's members get a table set (rows are judged at the split's cap, its trainers sit far below it, and there's
  no earlier split to fall back on; your call, 2026-11-19: fine as is). Later splits 62-94%. A member that hasn't
  reached an evolution its row's form already has, and most of the 15% of slots drawn from all of PkDB, have no
  row. A set from an earlier split's row was judged against that split's bosses, not this one's.
- Sampler set teams: Smeargle takes its row's sketched moves at any level, as Step 4b's table does (how many
  Sketches its level allows isn't checked).
- Sampler: `scenarios.set_rows` reads `DataBase/SetTable.json` itself, since `SearchEngine/sets.py` imports
  `scenarios.py` and its `table()` and `row_key` can't be imported back, so the row key format is written twice.
- Contested set (`make_bench_set --contested`): bench-set scenarios are left out by comparing whole scenarios,
  worths included, so a bench team drawn again with other worths wouldn't be caught (`datagen._key` ignores
  worths). Never seen: Stage A's data run dropped 0 bench scenarios in 190k battles.
- Data: the RP sheet's DEX tab lists Heatran as genderless, while [SD] and [pp] give it a gender. PkDB keeps a
  gender and has [SD]'s 50/50 as its `female_share` (your call, 2026-11-15).

## App and installer

- Installer: `NeuralNetwork` is in `BACKEND_DIRS` since Step 7, so the app ships its training-only modules
  (`train.py` imports torch when it runs; nothing in the backend imports it). Since Step 9 the test sets stay out.
- Installer: `build_python.py`'s stamp is the Python version and the .venv's packages, not `RUNTIME`, so adding a
  package there doesn't reinstall on a PC with an earlier bundle. Delete
  `frontend/build/backend/python/.bundle-stamp` first.
- App: weights that don't load (missing, broken, another layout or encoder) leave the searches on rollouts, and
  only the backend log says so (your call, 2026-11-23: the app doesn't show which one runs).
  `test_the_shipped_network_loads` and the installer's smoke test catch it.
- App: `backend.replay_search` replays a search recorded with another network with `APP_MODEL`, with a note, so it
  may not repeat.
- Installer: it isn't code-signed, so Windows SmartScreen can warn on the first run of a new version.

## Benchmarks

- Benchmarks: `quality` and the `tuning` stages share seeds (`100_000 * iters + i`), so re-running `quality`
  isn't an independent check of values `tuning` chose. `tuning`'s fresh-seed stage is.
- Benchmarks on the i5: at this repo's folder depth, `.numba_cache/benchmarks/...` reaches the 260
  character path limit and the compile fails. `PBO_CACHE_ROOT` set to a short folder gets around it.
- Benchmarks: `tuning.py`'s `_set_values` changes `Node.best_action.__defaults__`, but since Step 1b selection
  reads `my_mcts.TREE_C` (`_select_expand`), so its `c` arms all run with c 0.3. Only `ROOT_C` still changes.
  `NeuralNetwork/arena.py` sets `my_mcts.TREE_C` and `ROOT_C`.
- Benchmarks: `search`'s Tree KB/it column is an RSS difference over one run and swings 3x with no code
  change (Roark weak 1.94 and 6.04 on the same code, 2026-11-15). It can't show a memory change per node.
- Benchmarks: the runner says "about 90 s after a source change" but took 181-215 s on the 7800X3D after a
  `SearchEngine/` change (2026-11-14/15).
- Gate 2 (`benchmarks/gate2.py`): the speed multiple interpolates between rollout budgets in log time, and on a
  flat stretch of the rollout curve (0.1 to 0.5 s on the Roark set) a small value gain reads as a large
  multiple. More rollout budgets, or a CI on the multiple, would make it trustworthy.
- `benchmarks/gate2.py`'s `MODEL` is shared by gate2, gate2c and gate2app, so the bench-set gate2 now runs
  `who_all` too. It hasn't been run with it since Stage A.
  Since 2026-11-23 `MODEL` is `loop_gen3`, the app's model.
  Since 2026-11-25 the app's model is `loop_gen3_policy` and its search uses the policy, but `MODEL` is still
  `loop_gen3` without it, so gate2app no longer plays the app's search (your call: not updated).
- Gate 2: network battles search 19-20 decisions against rollouts' 11-12 on the contested set (15 against 11
  on the bench set). Possibly more switching to keep Pokemon alive; not looked into.
  At 10 s per decision (2026-11-21): 15.1 against 10.5 (losses 15.8 against 9.4), and the stop rule fires on
  24% of the network's decisions against 35%, so a battle in the app needs about 60% more search time.
  Why (2026-11-21, `docs/NN_MEASUREMENTS.md`): stall stretches of status moves and switching back and forth in
  11% of battles, where the network's win estimate is 88% and those battles win 54%. The search picks
  positions the network overrates and that its training data rarely has. Those battles lose value -0.139
  against rollouts.
- `benchmarks.run` has no stall section (NN_PLAN 8c planned one). The stall share is in every arena summary
  now (`summarize`'s `stalled`) and in the loop's reports, but not in the gate2 report tables.
- The metric keys `network/shell_encode_us` and `data/shell_encode_us` keep the shell's name so the reports stay
  comparable; they now time Step 3's encoder.

## Trainers

- Trainers: `terrain` is the map's battle background ([pp] CalcTerrain's fallback). The tile the player stands
  on (tall grass, sand, snow, mud) can override it in the game, and the sheet doesn't say which.
- Trainers: three sheet natures no [pp] class's personality gives are kept as the sheet has them: Gym Leader
  Byron's Bastiodon, Gentleman Backlot's Espeon, Poké Kid Danielle's Raichu. Galactic Grunt [954] has only a
  genderless Shedinja, so its class gender is a guess (male); only the sprite depends on it.

## Tracker, Box, Setup, UI, Lint

- Frontend: `common/IterationsInput.tsx` has no user left.
- Tracker: met locations come from vanilla [pp] `header.json`s, RP's ROM wasn't read. The sheet's
  "met location" notes agree on every location they mention (Routes 204, 205, 212, the Lost Tower).
- Tracker: two box Pokemon of one evolution line (only in a box saved while the box could still add any
  species) move to the death box together, since the tracker and the box match by line. Clearing a row removes only the first one.
- Tracker: a sprite that fills its frame (Gyarados, Onix) covers part of its card's text at 2x.
- Tracker: the starter lock only hides its ✕. Deleting its entry from the PC box still works; the starter stays
  chosen and shows "Not in your box".
- Tracker: Veilstone City is the last location on the Pokémon tab (the sheet's encounter tab lists it with the
  legendaries). The Items tab puts it after Route 215 (`PLACED_AFTER`).
- Tracker items: a pickup's id is the sheet's text (location, area, item, how), so a re-import after the sheet
  rewords one of those un-ticks it. Ids no longer in the data are ignored.
- Tracker locks: badges are ignored (HM03 alone unlocks Surf, no Fen Badge check), a rod unlocks fishing spots
  only reachable by Surf, and Honey Tree / Poké Radar tables are never locked (Honey isn't in the tab, the Radar
  comes from Rowan at the start).
- Tracker items: the iTEMS/TMs tab only lists notable items (no Potions, Balls, berries).
- Box: a one-gender species (12 male only, 18 female only, [SD] and [pp] agree) starts Male and can be
  set to either, so Nidoran♀ can be saved Male. PkDB only marks the genderless ones.
- Box: an entry saved with a gender before PkDB marked its species genderless keeps its ♂ / ♀ mark until
  it's edited. Battles already ignore it (`_build_battle`).
- Box: a held item is only set and shown in the party, the box editor and summary don't have it.
- Save import: a held item not in ItemDB (most of the game's: Potions, Balls, TMs) and Klutz are left empty,
  with a note in the preview. Ice Stone has no id in the tables, so a held one isn't read.
- Save import: only checked against one early-game save (party and box 1). Forms (Rotom, Wormadam, Deoxys,
  Giratina, Shaymin), eggs and the death box follow Dynamic-Calc's reader but weren't seen in a real save.
- Save import: with two box Pokémon of one evolution line it updates the first one.
- Save import: the Tracker still lists Route 201's own encounters, the import just never fills that row.
- Setup: below 1800×900 (full HD at 125% Windows scaling is 1536×864) the side panels stay small and a party of
  5-6 takes 3 rows and scrolls.
- Setup: a party card's ✕ reflows the cards, so a sprite can land under the cursor and open its hover card.
- Setup: at 3× a sprite that fills its frame (Gyarados) pokes a few pixels past its party card's edge.
- Lint: the `calculateStats` export in `PokemonSlots.tsx` fails `react-refresh/only-export-components`, and so do
  `ui/button.tsx` and `ui/combobox.tsx`. `ConfigureView.tsx` has two `react-hooks/exhaustive-deps` warnings.
- Docs: `docs/APP_NOTES.md` gives `python -m DataBase.import_save_ids [enums.js]` as the generator of
  `frontend/src/lib/saveIds.ts`, but `DataBase/import_save_ids.py` isn't in the repo and never was in git.
- Setup: the Worth box under Level makes the party scroll 100px at 1440x900 (it didn't before). Full HD and
  1920x1000 don't scroll.
- Setup: after a reload the Worth tooltip shows the backend's last computed split for a member of that name,
  even when its worth was computed for another party or trainer.
- Setup: the hidden Setup tab's "Computing worth" label can lag a few seconds behind a search start: the
  backend has stopped the job, the next websocket message hasn't come yet.

## Out of scope

- Double and multi battles: Spear Pillar (Mars + Jupiter, with Barry as partner), Riley's tag battle on Iron
  Island, and Twins and couples on routes. I play them without the tool. TODO.txt's "Doubles: Bide" goes with them.
- Post-game trainers and rematches (the sheet's POST GAME and REMATCHES tabs).
- The plates (Multitype's and Judgment's type change): post-Champion pickups. Arceus itself is in, and without a
  plate Judgment is a plain Normal move.
