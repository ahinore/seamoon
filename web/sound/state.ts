// The numbers of `SeamoonEngine::listen` (crates/seamoon-web/src/sound.rs) by name.

const HEAD = 60;
const NAMES = {
  mode: 0, moon: 1, speed: 2, alt: 3, agl: 4, sun: 5, biome: 6, rain: 7, snow: 8, sand: 9, mist: 10, flash: 11, bellPan: 12, room: 13, roomFolk: 14,
  shore: 15, shorePan: 16, river: 17, falls: 18, fallsPan: 19, volcano: 20, tier: 21, depth: 22, culture: 23, hour: 24, folk: 25, traffic: 26, riding: 27,
  port: 28, portKind: 29, portPan: 30, walk: 31, onFeet: 32, swims: 33, footing: 34, thrust: 36, rpm: 37, gear: 38, slip: 39, grounded: 40, boost: 41, paved: 42,
  jolt: 43, boarding: 44, legs: 45, shaping: 46, hatch: 47, keel: 48, afloat: 49, stall: 50, doorOpen: 51, bell: 52, sea: 53, bellRings: 54, door: 55, doorPan: 56,
  quayPan: 57, quay: 58, quayKind: 59,
} as const;

export interface Car { id: number; d: number; pan: number; v: number; kind: number }
export interface Train { id: number; d: number; pan: number; v: number; doors: number }
export interface Beast { kind: number; d: number; pan: number }
export type Scene = { [K in keyof typeof NAMES]: number } & { cars: Car[]; trains: Train[]; beasts: Beast[] };

/** `Biome` in the engine. */
export const B = {
  Rainforest: 0, Savanna: 1, Dunes: 2, Badlands: 3, SaltPan: 4, Steppe: 5, Woods: 6, Bamboo: 7, Blossom: 8, Autumn: 9, Taiga: 10, Tundra: 11, IceCap: 12,
  Marsh: 13, Mangrove: 14, Alpine: 15, Volcanic: 16, Beach: 17, Oasis: 18, Meadow: 19, LakeShore: 20,
} as const;

export function readScene(t: ArrayLike<number>): Scene {
  const s = {} as Record<string, unknown>;
  for (const [k, i] of Object.entries(NAMES)) s[k] = t[i];
  let at = HEAD;
  const list = (n: number, make: (o: number) => unknown) => {
    const count = t[at++];
    const out = Array.from({ length: count }, (_, i) => make(at + i * n));
    at += count * n;
    return out;
  };
  s.cars = list(5, (o) => ({ id: t[o], d: t[o + 1], pan: t[o + 2], v: t[o + 3], kind: t[o + 4] }));
  s.trains = list(5, (o) => ({ id: t[o], d: t[o + 1], pan: t[o + 2], v: t[o + 3], doors: t[o + 4] }));
  s.beasts = list(3, (o) => ({ kind: t[o], d: t[o + 1], pan: t[o + 2] }));
  return s as unknown as Scene;
}
