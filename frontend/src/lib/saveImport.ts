import type { BoxEntry, EncounterDB, EncounterStatus, NuzlockeRun, PokemonData } from "../types";
import { displayName } from "./format";
import { boxEntryOf, genderFor, setDeadInRun, withRow, type LineOf } from "./nuzlocke";
import { BOX_COUNT, type SaveData, type SaveMon } from "./saveReader";

// What importing a save would do to the box and the Tracker. Nothing is stored until it's confirmed.

// The game's last PC box is the death box
const DEAD_BOX = BOX_COUNT - 1;
// The starter is given on Route 201 and is that route's encounter: nothing else is logged there
const STARTER_LOCATION = "Route 201";

export interface ImportRow {
  kind: "new" | "updated" | "same" | "skipped";
  species: string;
  dead: boolean;
  changes: string[]; // what an update changes ("Lv. 11 → 14"), or why it was skipped
  notes: string[]; // what the save has that couldn't be taken, and what happened on the Tracker
  before?: BoxEntry; // the box entry an update replaces
  after?: BoxEntry;
}

export interface ImportPlan {
  rows: ImportRow[];
  box: BoxEntry[];
  run: NuzlockeRun;
  broken: number;
}

// The save's Pokémon as a box entry, and what had to be left out of it
function toEntry(mon: SaveMon, data: PokemonData, dead: boolean) {
  const notes: string[] = [];
  const known = mon.moves.filter((move) => data.moves.includes(move));
  const leftOut = mon.moves.filter((move) => !known.includes(move));
  if (leftOut.length) notes.push(`Left out, not supported yet: ${leftOut.join(", ")}`);
  const ability = data.abilities.includes(mon.ability) ? mon.ability : "";
  if (!ability) notes.push(`Ability ${mon.ability || "unknown"} isn't supported: pick one`);
  const item = data.items.includes(mon.item) ? mon.item : null;
  if (mon.item && !item) notes.push(`Held ${mon.item} isn't supported: left out`);
  const entry: Omit<BoxEntry, "id"> = {
    name: mon.species,
    gender: genderFor(data, mon.species, mon.gender),
    nature: mon.nature,
    ability,
    level: mon.level,
    moves: [...known, "", "", "", ""].slice(0, 4),
    ivs: mon.ivs,
    item,
    friendship: mon.friendship,
    exp: mon.exp,
    dead,
  };
  return { entry, notes };
}

function changesBetween(before: BoxEntry, after: BoxEntry): string[] {
  const changes: string[] = [];
  const same = (x: unknown, y: unknown) => JSON.stringify(x) === JSON.stringify(y);
  if (before.name !== after.name) {
    changes.push(`${displayName(before.name)} → ${displayName(after.name)}`);
  }
  if (before.level !== after.level) changes.push(`Lv. ${before.level} → ${after.level}`);
  if (!same(before.moves, after.moves)) changes.push("Moves");
  if (before.ability !== after.ability) changes.push(`Ability ${after.ability || "—"}`);
  if (before.nature !== after.nature) changes.push(`${after.nature} nature`);
  if (before.gender !== after.gender) changes.push("Gender");
  if (!same(before.ivs, after.ivs)) changes.push("IVs");
  if ((before.item ?? null) !== (after.item ?? null)) changes.push(`Item ${after.item ?? "none"}`);
  if (before.friendship !== after.friendship) changes.push("Friendship");
  if (before.level === after.level && (before.exp ?? null) !== (after.exp ?? null)) changes.push("Exp.");
  if (!before.dead && after.dead) changes.push("Died");
  return changes;
}

// Logs the Pokémon on the Tracker when its line isn't there yet. Returns the run and what to tell.
function logOnTracker(
  run: NuzlockeRun,
  mon: SaveMon,
  status: EncounterStatus,
  db: EncounterDB,
  lineOf: LineOf,
): { run: NuzlockeRun; note: string } {
  const line = lineOf(mon.species);
  const encounter = { species: mon.species, status };
  const where = mon.metLocation;

  if (run.starter.species && lineOf(run.starter.species) === line) {
    return { run: withRow(run, null, { ...run.starter, species: mon.species }), note: "" };
  }
  const logged = Object.entries(run.encounters).find(
    ([, row]) => row.species && row.status !== "missed" && lineOf(row.species) === line,
  );
  if (logged) {
    return { run: withRow(run, logged[0], { ...logged[1], species: mon.species }), note: "" };
  }
  if (where === STARTER_LOCATION) {
    const isStarter = db.starters.some((starter) => lineOf(starter) === line);
    if (isStarter && !run.starter.species) {
      return { run: withRow(run, null, encounter), note: "Tracker: the starter" };
    }
    return { run, note: `Met on ${STARTER_LOCATION}, the starter's: not on the Tracker` };
  }
  const tables = db.locations[where];
  if (!tables || !tables.some((t) => t.mons.some((m) => lineOf(m.name) === line))) {
    return { run, note: `Met at ${where || "an unknown place"}: not on the Tracker` };
  }
  const taken = run.encounters[where];
  if (taken?.species) {
    return {
      run,
      note: `${where} already has ${displayName(taken.species)}: not on the Tracker`,
    };
  }
  return { run: withRow(run, where, encounter), note: `Tracker: ${where}` };
}

export function planImport(
  save: SaveData,
  box: BoxEntry[],
  run: NuzlockeRun,
  data: PokemonData,
  db: EncounterDB,
  lineOf: LineOf,
): ImportPlan {
  const rows: ImportRow[] = [];
  const seen = new Set<string>();
  let nextBox = box;
  let nextRun: NuzlockeRun = run.player ? run : { ...run, player: save.player };

  for (const mon of save.mons) {
    const dead = mon.box === DEAD_BOX;
    const skip = (why: string) =>
      rows.push({ kind: "skipped", species: mon.species, dead, changes: [why], notes: [] });
    if (mon.egg) {
      skip("Still an egg");
      continue;
    }
    if (!data.pokemon.includes(mon.species)) {
      skip("Not a Pokémon this app knows");
      continue;
    }
    const line = lineOf(mon.species);
    if (seen.has(line)) {
      skip("Its evolution line is already in the save");
      continue;
    }
    seen.add(line);

    const { entry, notes } = toEntry(mon, data, dead);
    const before = boxEntryOf(nextBox, lineOf, mon.species);
    // An import never brings a Pokémon back: one dead in the app stays dead
    const after: BoxEntry = before
      ? { ...before, ...entry, dead: !!before.dead || dead }
      : { ...entry, id: crypto.randomUUID() };
    const changes = before ? changesBetween(before, after) : [];
    nextBox = before
      ? nextBox.map((e) => (e === before ? after : e))
      : [...nextBox, after];

    const logged = logOnTracker(nextRun, mon, after.dead ? "dead" : "caught", db, lineOf);
    nextRun = logged.run;
    if (logged.note) notes.push(logged.note);
    if (after.dead) nextRun = setDeadInRun(nextRun, lineOf, mon.species, true);

    rows.push({
      kind: !before ? "new" : changes.length ? "updated" : "same",
      species: mon.species,
      dead: !!after.dead,
      changes,
      notes,
      before,
      after,
    });
  }
  return { rows, box: nextBox, run: nextRun, broken: save.broken };
}
