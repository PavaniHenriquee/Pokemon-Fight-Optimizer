// Describes the shape of every JSON object the backend sends.
// Having this lets TypeScript catch mistakes as you write the frontend.

export interface MoveEntry {
  name: string;
  pp: number;
  max_pp: number;
  type?: string; // live type from the battle array ("Fire"), Hidden Power keeps its IV type
  category?: string; // "Physical" | "Special" | "Status"
  power?: number;
}

export interface PokemonState {
  id: number;
  name: string;
  level?: number;
  gender?: string | null; // "Male" | "Female", null when genderless
  ability?: string; // live, so Worry Seed or Trace shows
  ability_known?: boolean; // my active only: the AI reads my real ability, no longer a guess
  types?: string[]; // live types, e.g. ["Grass", "Poison"]
  hp: number;
  max_hp: number;
  status: string; // "BRN" | "PAR" | "SLP" | ""
  vol_status: string[]; // ["Confused", "Leech Seed", "Choice: Tackle", "Substitute 17 HP", "Locked: Outrage"]
  stages: Record<string, number>; // { "Atk": 2, "SpD": -1 } — only non-zero
  item?: string;
  moves?: MoveEntry[];
  speed?: number; // effective turn-order speed: stages, paralysis, items, abilities, Tailwind
  level_gain?: number; // my active only: levels gained since the search's root
}

export interface SnapshotData {
  phase: "TURN_START" | "DEATH" | "BATON_PASS";
  opp_active: number;
  terminal: boolean;
  my: PokemonState | null; // null when phase === "DEATH"
  opp: PokemonState | null;
  my_bench: BenchEntry[];
  opp_bench: BenchEntry[];
  trainer_items?: string[];
  turn: number;
  field?: FieldState;
}

// A side condition that's up: timed ones carry turns left, Spikes and Toxic Spikes their layers
export interface SideEffect {
  name: string;
  turns?: number;
  layers?: number;
}

export interface FieldState {
  weather: string; // "" | "Rain" | "Sandstorm" | "Sun" | "Hail"
  weather_turns: number; // 0 = permanent
  weather_suppressed?: boolean; // a living active has Cloud Nine or Air Lock
  gravity_turns: number; // 0 = no Gravity
  trick_room_turns: number; // 0 = no Trick Room
  my_side: SideEffect[];
  opp_side: SideEffect[];
}

// One thing the foe did after an action, a dropdown in the outcome pane
export interface OppMoveRow {
  label: string; // "Pound", "Didn't move", "Pound, then Leer" over forced turns
  visits: number;
  win_chance: number; // 0–1
}

export interface ActionData {
  action_type: number; // 1 = MOVE, 2 = SWITCH
  action_idx: number;
  label: string; // e.g. "Ember" or "→ Squirtle"
  total_visits: number;
  win_chance: number; // 0–1
  dead_avg: number;
  current_pp: number | null; // current PP for moves, null for switches
  max_pp: number | null;     // max base PP from MoveDB, null for switches
  pp_up?: number;            // PP Up count (0-3)
  move_type?: string | null; // null for switches and Struggle
  category?: string | null;
  power?: number | null;
  opp_moves: OppMoveRow[]; // most often first, empty when the foe had no turn (I picked a replacement)
  nodes: TreeNode[]; // the multiple possible outcomes after this action
}

export interface TreeNode {
  id: string;
  visits: number;
  wins: number;
  win_chance: number;
  dead_avg: number;
  snapshot: SnapshotData;
  opp_moves: Record<string, number>; // visits that got here per OppMoveRow label
  actions: Record<string, ActionData>; // key = "1_0", "2_3", etc.
}

// What the backend sends over WebSocket
export interface WSMessage {
  type: "tree_update" | "waiting" | "status";
  iterations: number;
  running: boolean;
  stopped_by?: "converged" | "memory" | null; // why the search ended by itself, null for Stop
  settled?: boolean; // the best move and its value stopped changing, the search goes on
  error?: string | null; // traceback when the MCTS worker crashed
  compiling?: boolean; // the backend's startup warm-up is compiling / loading the engine
  worth?: WorthStatus | null; // the last worth computation, null before the first
  best_party?: BestPartyStatus | null; // the last best-party pick, null before the first
  tree?: TreeNode;
}

// The backend's best-party pick (docs/PARTY_PLAN.md Step 4), on the websocket
export interface BestPartyStatus {
  id: number;
  trainer: string;
  running: boolean;
  stage: string | null; // the picker's stage, "warm-up" while the engine still compiles
  done: number;
  total: number;
  result: BestPartyResult | null; // null while running or stopped
  error: string | null;
}

// A party's expected battle: its value, win share, and deaths in a win
export interface PartyOdds {
  value: number;
  win: number;
  dead: number;
}

// A move a member learns on the way. replaces null: an empty slot. doubt: the trainer's Pokémon it needs more
// hits on with it, and without: the odds without it (null when not doubted or out of time)
export interface PartyLearn {
  move: string;
  at: number | null;
  replaces: string | null;
  doubt: string[];
  without: PartyOdds | null;
}

// A member with one evolution held off: it waits until "until", then evolves at evolves_at (null: not by its
// level), for the moves in "for"
export interface HeldOff {
  until: number;
  evolves_at: number | null;
  for: string[];
  name: string;
  ability: string;
  gender: string | null;
  exp: number | null;
  moves: string[];
  learns: PartyLearn[];
  skips: string[];
  odds: PartyOdds | null; // null: out of time
}

export interface PartyEvolution {
  at: number;
  from: string;
  into: string;
  held_off: HeldOff | null;
}

export interface PartyMember {
  id: string; // its box entry
  name: string;
  level: number;
  item: string | null;
  ability: string;
  gender: string | null;
  exp: number | null;
  moves: string[];
  worth: number;
  learns: PartyLearn[];
  skips: string[]; // moves offered on the way and declined
  evolves: PartyEvolution[];
  was: { name: string; level: number; item: string | null; moves: string[] };
  beats: string[]; // the trainer's Pokémon it wins its duel against
  first: string[]; // the ones it moves first against
}

export interface PartyNote {
  id: string | null;
  name: string;
  why: string;
}

export interface BestPartyResult {
  party: PartyMember[]; // the lead first
  combos: { name: string; by: string[]; helps: string[] }[]; // box ids
  value: number;
  win: number;
  dead: number;
  current: PartyOdds | null; // the Setup party's, null without one
  keep_current: boolean; // the pick isn't ahead of it
  level_ups: number;
  before_the_boss: boolean;
  kept_back: PartyNote[]; // left out: this fight's exp could take them past the cap
  warnings: PartyNote[]; // brought anyway
  prices: "box" | "given" | "default"; // default: the box's worth ran out of time
  left_out: PartyNote[];
  stopped: string[]; // stages whose time ran out
  seconds: Record<string, number>;
}

// A party member's computed worth (WORTH_PLAN.md): now and later are its worth from this split's fights and
// from later splits', before rounding and the 400 cap
export interface WorthResult {
  worth: number;
  now: number;
  later: number;
  plans: WorthPlan[]; // per later split, what it fights as
  partners: [string, number][]; // party members it adds the most with, and how much (worth scale)
}

// A party member projected to a later split, its set chosen against that split's bosses (WORTH_PLAN.md
// Step 4b): each move with the share of its judge score lost when swapped for its best replacement, null when
// not measured (a table set other than the row's best, a support move)
export interface WorthPlan {
  split: string;
  name: string;
  level: number;
  moves: [string, number | null][];
  item?: [string | null, number | null]; // the held item it gets, with the share of its judge score lost without it
  source?: "table" | "search"; // the set came from DataBase/SetTable.json's shortlist or a full set search
}

// The backend's worth computation, on the websocket
export interface WorthStatus {
  id: number;
  running: boolean;
  done: number;
  total: number;
  result: Record<string, WorthResult> | null; // by party member's name, null while running or stopped
  error: string | null;
}

export interface IVs {
  HP: number;
  Attack: number;
  Defense: number;
  "Special Attack": number;
  "Special Defense": number;
  Speed: number;
}

export interface BoxEntry {
  id: string;
  name: string;
  gender: string | null;
  nature: string;
  ability: string;
  level: number;
  moves: string[];
  ivs: IVs;
  item?: string | null; // set from the party, the box has no field for it
  friendship?: number; // 0-255, for Return and Frustration; missing means 255
  exp?: number | null; // total exp, like the save; missing: unknown, it doesn't level up in a search
  dead?: boolean; // in the death box: can't join the party, still counts for the species clause
}

export interface PokemonConfig {
  name: string;
  gender: string | null;
  level: number;
  ability: string;
  nature: string;
  moves: string[]; // up to 4, empty string = unused slot
  ivs?: IVs;
  item?: string;
  friendship?: number; // missing: 255 for mine, the species' base friendship for a trainer's
  exp?: number | null; // total exp, missing: unknown (and every trainer's)
  worth?: number; // the price of its death, 0-400, mine only; missing: 100. Not saved in the box
  worth_manual?: boolean; // typed by hand: a computed worth doesn't replace it until the box is cleared
}

export interface BaseStats {
  HP: number;
  Attack: number;
  Defense: number;
  "Special Attack": number;
  "Special Defense": number;
  Speed: number;
}

export interface PokemonData {
  pokemon: string[];
  moves: string[];
  natures: string[];
  abilities: string[];
  items: string[];
  nameToId: Record<string, number>;
  baseStats: Record<string, BaseStats>;
  natureMultipliers: Record<string, Record<string, number>>;
  moveInfo?: Record<string, MoveInfo>;
  pokemonTypes?: Record<string, string[]>;
  pokemonAbilities?: Record<string, string[]>; // each species' possible abilities
  learnsets?: Record<string, [number, string][]>; // level-up moves in game order, some not in MoveDB yet
  genderless?: string[];
  naturalGift?: Record<string, NaturalGift>; // by berry
  growth?: Record<string, number>; // each species' row of expTable
  expTable?: number[][]; // by growth, the total exp each level (0-100) starts at
}

// What Natural Gift becomes with a berry held
export interface NaturalGift {
  type: string;
  power: number;
}

export interface MoveInfo {
  type: string;
  category: string;
  power: number;
  accuracy: number | boolean | null; // true = never misses
  pp: number | null;
}

export interface PokemonEntry {
  slot: number;
  pok_id: number;
  name: string;
  hp: number;
  max_hp: number;
}

export interface NodeInfoData {
  my_active: PokemonEntry | null; // null in DEATH phase
  opp_active: PokemonEntry;
  my_bench: PokemonEntry[]; // alive bench only
}

// One click on the way to a node, what ContinueConfig.path takes
export interface PathClick {
  node_id: string;
  opp_move: string | null; // the OppMoveRow label it was picked under
}

// /spite_pp: a foe a Spite of mine hit on the way to the node, its moves with a suggested PP
export interface SpitePpMove {
  move_slot: number;
  name: string;
  pp: number;
  max_pp: number;
}

export interface SpitePpRow {
  slot: number; // the foe's party slot
  pok_id: number;
  name: string;
  moves: SpitePpMove[];
}

export interface TrainerEntry {
  split: string; // the sheet's split tab ("Roark" ... "Champion"), the file is in story order
  id?: number; // [pp] trainer id, missing when the sheet doesn't give one
  sprite: string;
  team: PokemonConfig[];
  trainer_items?: string[];
  terrain?: string; // Nature Power's battle terrain, plain when missing
  if_starter?: string; // a rival variant: only met if the player chose this starter
  if_player?: string; // only met if the player is this gender ("Male" / "Female")
  lacks?: string[]; // added by /trainers: what the engine can't run yet, missing when nothing
}

export type TrainerDB = Record<string, TrainerEntry>;

// DataBase/EncounterDB.json: what can be met at each location, in the sheet's story order
export interface EncounterTable {
  area: string; // part of the location the sheet's block covers ("South", "B1F"), can be empty
  method: string; // "Grass (6-7)", "Old Rod (10)", "Gift from Mom", ...
  // rates: the sheet's percentages, [morning, day, night] or a single one (surf, a rod, Poké Radar).
  // Missing for a gift, a trade or a static encounter.
  mons: { name: string; level: string; rates?: number[] }[];
}

export interface Evolution {
  name: string;
  how: string; // the sheet's words: "Lv. 16", "Use Water Stone", "Male Use Dawn Stone"
}

export interface EncounterDB {
  starters: string[];
  locations: Record<string, EncounterTable[]>;
  evolution_lines: string[][]; // for the species clause
  evolutions: Record<string, Evolution[]>; // what a species evolves into, only the ones that evolve
}

export type EncounterStatus = "caught" | "missed" | "dead";

export interface NuzlockeEncounter {
  species: string;
  status: EncounterStatus;
}

export interface NuzlockeRun {
  player: "" | "Male" | "Female";
  starter: NuzlockeEncounter; // species is empty until chosen
  encounters: Record<string, NuzlockeEncounter>; // by location, a missing one is still open
  last_trainer: string; // the trainer picked last in Setup, empty until one is
  items: string[]; // ItemPickup ids picked up, on the Tracker's Items tab
  bag: Record<string, number>; // item → how many I own (held ones included), on the Tracker's Bag tab
}

// DataBase/ItemLocationDB.json: what can be picked up at each location, in story order
export type PickupKind = "item" | "key" | "tm"; // key: only the rods

export interface ItemPickup {
  id: string; // what the run keeps
  item: string; // "Quick Claw", "TM76", "Good Rod"
  kind: PickupKind;
  area: string; // part of the location ("North", "Game Corner"), can be empty
  how: string; // "Hidden", "Gift from Roark", "Held by the gift Bulbasaur", can be empty
  move?: string; // a TM or HM's move and its type
  type?: string;
}

export interface ItemLocationDB {
  locations: Record<string, ItemPickup[]>;
}

export interface BenchEntry {
  slot: number;
  id: number;
  name: string;
  hp: number;
  max_hp: number;
  status: string;
  level: number;
  gender?: string | null;
  ability?: string;
  types?: string[];
  item?: string;
  moves?: MoveEntry[];
  level_gain?: number; // levels gained since the search's root
}
