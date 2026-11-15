import type { Evolution, PokemonData } from "../types";

// Exp as the summary screen shows it: how much is left to the next level. The box keeps the total, like
// the save does; null when it isn't known (that Pokémon doesn't level up in a search).

const MAX_LEVEL = 100;

// The total exp a level starts at, null when the species' growth isn't known
export function levelStart(data: PokemonData, species: string, level: number): number | null {
  const growth = data.growth?.[species];
  const table = growth === undefined ? undefined : data.expTable?.[growth];
  if (!table) return null;
  return table[Math.max(1, Math.min(MAX_LEVEL, level))];
}

// Exp left to the next level, null when unknown or at level 100
export function toNextLevel(
  data: PokemonData,
  species: string,
  level: number,
  exp: number | null | undefined,
): number | null {
  if (exp === null || exp === undefined || level >= MAX_LEVEL) return null;
  const next = levelStart(data, species, level + 1);
  const start = levelStart(data, species, level);
  if (next === null || start === null) return null;
  return next - Math.max(start, Math.min(next - 1, exp));
}

// The total exp for a "to next level" typed in, kept inside the level (1 to the whole level)
export function expFromToNext(
  data: PokemonData,
  species: string,
  level: number,
  toNext: number,
): number | null {
  const next = levelStart(data, species, level + 1);
  const start = levelStart(data, species, level);
  if (next === null || start === null) return null;
  return next - Math.max(1, Math.min(next - start, Math.round(toNext)));
}

// What a Pokémon that leveled up in the battle evolves into after a win: a plain "Lv. N" evolution it
// reached, not while holding an Everstone ([pp] BattleSystem_CheckEvolution, EVO_CLASS_BY_LEVEL).
// Friendship, time of day and the other level conditions aren't checked: null for them.
export function levelEvolution(
  evolutions: Record<string, Evolution[]> | undefined,
  species: string,
  level: number,
  item: string | null | undefined,
): string | null {
  if (item === "Everstone") return null;
  for (const evo of evolutions?.[species] ?? []) {
    const m = /^Lv\. (\d+)$/.exec(evo.how);
    if (m && level >= Number(m[1])) return evo.name;
  }
  return null;
}
