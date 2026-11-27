import type {
  BestPartyResult,
  BoxEntry,
  HeldOff,
  PartyEvolution,
  PartyLearn,
  PartyMember,
  PartyOdds,
  PokemonConfig,
} from "../types";

// The picker's stages as the button shows them while it runs
export const STAGE_NAMES: Record<string, string> = {
  "warm-up": "waiting for the engine",
  prices: "pricing the box",
  members: "sorting the box",
  parties: "trying parties",
  leads: "trying leads",
  moves: "trying moves",
  items: "trying items",
  levels: "trying levels",
  check: "checking",
};

// What Apply asks about (docs/PARTY_PLAN.md Step 3d), by key: each evolution on the way ("id:level") and each
// doubtful move ("id:move"). true: as the pick has it (evolve, learn the move)
export type PartyChoices = Record<string, boolean>;

export const evolutionKey = (member: PartyMember, evo: PartyEvolution) => `${member.id}:${evo.at}`;
export const moveKey = (member: PartyMember, learn: PartyLearn) => `${member.id}:${learn.move}`;

// Better by the value, as the pick itself is chosen. Not measured (out of time): as the pick has it
function better(pick: PartyOdds, other: PartyOdds | null): boolean {
  return !other || pick.value >= other.value;
}

// "Clearly better": SearchEngine/party.py's WIN_LINE and DEAD_LINE, the lines it holds levels to before the
// Gym Leader
export const WIN_LINE = 0.01;
export const DEAD_LINE = 0.1;

// A doubtful move's estimate can be wrong (Wake's Yawn), so it's learned only when it wins clearly more or
// loses clearly fewer, never when that wasn't measured (your call, 2026-11-26)
function clearlyBetter(pick: PartyOdds, without: PartyOdds | null): boolean {
  return !!without && (pick.win >= without.win + WIN_LINE || pick.dead <= without.dead - DEAD_LINE);
}

// Each evolution starts on the choice with the better odds, each doubtful move on No unless it's clearly better
export function defaultChoices(result: BestPartyResult): PartyChoices {
  const choices: PartyChoices = {};
  for (const member of result.party) {
    for (const evo of member.evolves)
      choices[evolutionKey(member, evo)] = !evo.held_off || better(result, evo.held_off.odds);
    for (const learn of member.learns)
      if (learn.doubt.length > 0) choices[moveKey(member, learn)] = clearlyBetter(result, learn.without);
  }
  return choices;
}

// Whether the pick has anything to ask about
export function hasQuestions(result: BestPartyResult): boolean {
  return result.party.some(
    (member) => member.evolves.length > 0 || member.learns.some((learn) => learn.doubt.length > 0),
  );
}

// The first evolution held off, which the member's later ones follow (none happens after it)
export function heldEvolution(member: PartyMember, choices: PartyChoices): PartyEvolution | undefined {
  return member.evolves.find((evo) => evo.held_off && choices[evolutionKey(member, evo)] === false);
}

// The member as it'll be: the pick, or the held-off version, with the doubtful moves declined put back
export function chosenMember(
  member: PartyMember,
  choices: PartyChoices,
): Pick<HeldOff, "name" | "ability" | "gender" | "exp" | "moves"> {
  const held = heldEvolution(member, choices)?.held_off;
  const version = held ?? member;
  const moves = [...version.moves];
  for (const learn of member.learns) {
    if (choices[moveKey(member, learn)] !== false || !learn.replaces) continue;
    const slot = moves.indexOf(learn.move);
    if (slot >= 0 && !moves.includes(learn.replaces)) moves[slot] = learn.replaces;
  }
  return { name: version.name, ability: version.ability, gender: version.gender, exp: version.exp, moves };
}

const fourSlots = (moves: string[]) => [...moves, "", "", "", ""].slice(0, 4);

// Apply: the party in the pick's order, and the box with the same changes, as a party edit gives it (unsaved
// until Save or a search). A member already in the party keeps its worth. An item moved from a box Pokémon
// outside the party leaves it, so no item has more holders than copies (the bag's, or as many as held)
export function applyBestParty(
  result: BestPartyResult,
  choices: PartyChoices,
  box: BoxEntry[],
  team: PokemonConfig[],
  bag: Record<string, number>,
): { team: PokemonConfig[]; box: BoxEntry[] } {
  const byId = new Map(box.map((entry) => [entry.id, entry]));
  const changed = new Map<string, BoxEntry>();
  const party: PokemonConfig[] = [];
  for (const member of result.party) {
    const entry = byId.get(member.id);
    if (!entry || entry.dead) continue; // gone from the box, or dead, since the pick
    const now = chosenMember(member, choices);
    const moves = fourSlots(now.moves);
    const before = team.find((m) => m.name === entry.name);
    party.push({
      name: now.name,
      gender: now.gender,
      level: member.level,
      ability: now.ability,
      nature: entry.nature,
      moves,
      ivs: { ...entry.ivs },
      item: member.item ?? undefined,
      friendship: entry.friendship,
      exp: now.exp,
      worth: before?.worth,
      worth_manual: before?.worth_manual,
    });
    changed.set(entry.id, {
      ...entry,
      name: now.name,
      gender: now.gender,
      level: member.level,
      ability: now.ability,
      moves,
      item: member.item,
      exp: now.exp,
    });
  }
  const next = box.map((entry) => changed.get(entry.id) ?? { ...entry });
  for (const item of new Set(party.map((m) => m.item).filter((i): i is string => !!i))) {
    const copies = Math.max(bag[item] ?? 0, box.filter((entry) => entry.item === item).length);
    let extra = next.filter((entry) => entry.item === item).length - copies;
    for (const entry of next) {
      if (extra <= 0) break;
      if (entry.item === item && !changed.has(entry.id)) {
        entry.item = null;
        extra -= 1;
      }
    }
  }
  return { team: party, box: next };
}
