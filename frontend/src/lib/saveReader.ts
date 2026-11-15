import type { IVs } from "../types";
import { SAVE_IDS } from "./saveIds";

// Reads the party and the PC boxes out of a Pokémon Platinum save (.sav, or DeSmuME's .dsv: the same
// bytes with a footer after them). The layout follows hzla's Dynamic-Calc save reader, Platinum only.

export interface SaveMon {
  species: string; // PkDB's key, "" when the id isn't one
  level: number;
  gender: string | null; // "Male" | "Female", null when genderless
  nature: string;
  ability: string;
  moves: string[]; // the ones it knows, in order
  ivs: IVs;
  item: string; // "" when it holds nothing
  friendship: number;
  exp: number; // total
  metLocation: string;
  box: number | null; // 0-17, null in the party
  egg: boolean;
}

export interface SaveData {
  player: "Male" | "Female";
  mons: SaveMon[]; // the party, then the boxes in order
  broken: number; // Pokémon left out: their checksum didn't match
}

export const BOX_COUNT = 18;

const SAVE_SIZE = 0x80000;
const SECOND_COPY = 0x40000; // each block is stored twice, the older save in the other half
const SMALL_SIZE = 0xcf2c; // the trainer and the party
const BIG_START = 0xcf2c; // the boxes, right after the small block
const BIG_SIZE = 0x121e4;
const FOOTER_SIZE = 20; // link id, save count, block size, magic, block number and CRC
const MAGIC = 0x20060623;
const PLAYER_GENDER = 0x80;
const PARTY_COUNT = 0x9c;
const PARTY_START = 0xa0;
const PARTY_MON_SIZE = 236;
const BOX_START = 4; // inside the big block, after the current box's number
const BOX_MON_SIZE = 136;
const BOX_SLOTS = 30;
const WORDS = 64; // the encrypted part of a Pokémon, four blocks of 16
const BLOCK_WORDS = 16;

const NATURES = [
  "Hardy", "Lonely", "Brave", "Adamant", "Naughty", "Bold", "Docile", "Relaxed", "Impish", "Lax",
  "Timid", "Hasty", "Serious", "Jolly", "Naive", "Modest", "Mild", "Quiet", "Bashful", "Rash",
  "Calm", "Gentle", "Sassy", "Careful", "Quirky",
];

// Where blocks A to D sit, by ((personality >> 13) & 31) % 24
const BLOCK_ORDERS: number[][] = [];
for (let a = 0; a < 4; a++)
  for (let b = 0; b < 4; b++)
    for (let c = 0; c < 4; c++)
      for (let d = 0; d < 4; d++)
        if (new Set([a, b, c, d]).size === 4) BLOCK_ORDERS.push([a, b, c, d]);

function crc16(bytes: Uint8Array, start: number, end: number): number {
  let sum = 0xffff;
  for (let i = start; i < end; i++) {
    sum ^= bytes[i] << 8;
    for (let bit = 0; bit < 8; bit++) {
      sum = (sum & 0x8000 ? (sum << 1) ^ 0x1021 : sum << 1) & 0xffff;
    }
  }
  return sum;
}

interface Block {
  start: number;
  linkId: number;
  saveCount: number;
}

// The block if it's a Platinum one and its checksum holds
function blockAt(view: DataView, bytes: Uint8Array, start: number, size: number): Block | null {
  const footer = start + size - FOOTER_SIZE;
  if (view.getUint32(footer + 8, true) !== size || view.getUint32(footer + 12, true) !== MAGIC) {
    return null;
  }
  if (view.getUint16(footer + 18, true) !== crc16(bytes, start, footer)) return null;
  return {
    start,
    linkId: view.getUint32(footer, true),
    saveCount: view.getUint32(footer + 4, true),
  };
}

// One Pokémon's 64 words, decrypted and with its blocks back in A B C D order. null for an empty slot,
// "broken" when the checksum doesn't match.
function decrypt(view: DataView, offset: number): Uint16Array | null | "broken" {
  const personality = view.getUint32(offset, true);
  const checksum = view.getUint16(offset + 6, true);
  if (personality === 0 && checksum === 0) return null;
  const shuffled = new Uint16Array(WORDS);
  let seed = checksum;
  let sum = 0;
  for (let i = 0; i < WORDS; i++) {
    seed = (Math.imul(seed, 0x41c64e6d) + 0x6073) >>> 0;
    shuffled[i] = view.getUint16(offset + 8 + i * 2, true) ^ (seed >>> 16);
    sum = (sum + shuffled[i]) & 0xffff;
  }
  if (sum !== checksum) return "broken";
  const order = BLOCK_ORDERS[((personality >>> 13) & 31) % 24];
  const words = new Uint16Array(WORDS);
  for (let block = 0; block < 4; block++) {
    const from = order.indexOf(block) * BLOCK_WORDS;
    words.set(shuffled.subarray(from, from + BLOCK_WORDS), block * BLOCK_WORDS);
  }
  return words;
}

function readMon(view: DataView, offset: number, box: number | null): SaveMon | null | "broken" {
  const words = decrypt(view, offset);
  if (words === null || words === "broken") return words;
  const a = 0;
  const b = BLOCK_WORDS;
  const id = words[a];
  if (id === 0) return null;
  const flags = words[b + 12] & 0xff; // fateful, female, genderless, then the form number
  const base = SAVE_IDS.species[id] ?? "";
  const form = flags >> 3;
  const species = (form > 0 && SAVE_IDS.forms[base]?.[form - 1]) || base;

  const exp = (words[a + 4] | (words[a + 5] << 16)) >>> 0;
  const table = SAVE_IDS.exp[SAVE_IDS.growth[id] ?? 0];
  let level = 1;
  while (level < 100 && table[level] <= exp) level++;

  const ivWord = (words[b + 8] | (words[b + 9] << 16)) >>> 0;
  const iv = (shift: number) => (ivWord >>> shift) & 31;

  return {
    species,
    level,
    gender: flags & 4 ? null : flags & 2 ? "Female" : "Male",
    nature: NATURES[view.getUint32(offset, true) % 25],
    ability: SAVE_IDS.abilities[words[a + 6] >> 8] ?? "",
    moves: [0, 1, 2, 3].map((i) => SAVE_IDS.moves[words[b + i]] ?? "").filter(Boolean),
    ivs: {
      HP: iv(0),
      Attack: iv(5),
      Defense: iv(10),
      "Special Attack": iv(20),
      "Special Defense": iv(25),
      Speed: iv(15),
    },
    item: SAVE_IDS.items[words[a + 1]] ?? "",
    friendship: words[a + 6] & 0xff,
    exp,
    metLocation: SAVE_IDS.locations[words[b + 15]] ?? "",
    box,
    egg: !!((ivWord >>> 30) & 1),
  };
}

// Throws an Error with words for the user when the file isn't a readable Platinum save
export function readSave(bytes: Uint8Array): SaveData {
  if (bytes.length < SAVE_SIZE) {
    throw new Error("The file is too small to be a Pokémon Platinum save.");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const copies = [0, SECOND_COPY];
  const smalls = copies
    .map((copy) => blockAt(view, bytes, copy, SMALL_SIZE))
    .filter((block): block is Block => block !== null);
  const bigs = copies
    .map((copy) => blockAt(view, bytes, copy + BIG_START, BIG_SIZE))
    .filter((block): block is Block => block !== null);
  if (smalls.length === 0 || bigs.length === 0) {
    throw new Error("This isn't a Pokémon Platinum save, or it's corrupted.");
  }
  // The newest trainer block, and the box block saved with it: a save that didn't touch the boxes
  // leaves theirs where it was
  const small = smalls.reduce((best, block) => (block.saveCount > best.saveCount ? block : best));
  const big =
    bigs.find((block) => block.linkId === small.linkId) ??
    bigs.reduce((best, block) => (block.saveCount > best.saveCount ? block : best));

  const mons: SaveMon[] = [];
  let broken = 0;
  const add = (offset: number, box: number | null) => {
    const mon = readMon(view, offset, box);
    if (mon === "broken") broken++;
    else if (mon) mons.push(mon);
  };
  const partyCount = Math.min(bytes[small.start + PARTY_COUNT], 6);
  for (let i = 0; i < partyCount; i++) add(small.start + PARTY_START + i * PARTY_MON_SIZE, null);
  for (let slot = 0; slot < BOX_COUNT * BOX_SLOTS; slot++) {
    add(big.start + BOX_START + slot * BOX_MON_SIZE, Math.floor(slot / BOX_SLOTS));
  }
  return {
    player: bytes[small.start + PLAYER_GENDER] === 1 ? "Female" : "Male",
    mons,
    broken,
  };
}
