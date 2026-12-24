// A quiet score that is written while it plays: harmony, a tune that comes back, and long rests.
import { ROOTS } from './notes';
import type { Mixer } from './mixer';
import type { Scene } from './state';
import { B } from './state';

const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const pick = <T>(a: readonly T[]) => a[Math.floor(Math.random() * a.length)];
const chance = (p: number) => Math.random() < p;

type Inst = keyof typeof ROOTS;
/** Level at which an instrument sits right beside the others. */
const LEVEL: Record<string, number> = { piano: 0.30, keys: 0.14, harp: 0.34, koto: 0.30, mallet: 0.20, bell: 0.10, flute: 0.055, warm: 0.075, choir: 0.055, glass: 0.030 };
/** Instruments that keep sounding as long as they are held. */
const HELD: Inst[] = ['warm', 'choir', 'glass'];

const SCALES: Record<string, number[]> = {
  major: [0, 2, 4, 5, 7, 9, 11], lydian: [0, 2, 4, 6, 7, 9, 11], dorian: [0, 2, 3, 5, 7, 9, 10], minor: [0, 2, 3, 5, 7, 8, 10], mixo: [0, 2, 4, 5, 7, 9, 10], hijaz: [0, 1, 4, 5, 7, 8, 10], phrygian: [0, 1, 3, 5, 7, 8, 10],
};
/** Chords as steps of the scale, one for every bar or two. Chosen by ear for calm: few dominants, much third-relation. */
const WAYS: Record<string, number[][]> = {
  major: [[0, 5, 3, 4], [3, 0, 5, 4], [0, 2, 3, 3], [3, 4, 2, 5]], lydian: [[0, 1, 0, 1], [0, 1, 5, 4], [0, 4, 1, 1]], dorian: [[0, 3, 0, 6], [0, 6, 3, 3], [0, 2, 3, 6]],
  minor: [[0, 5, 2, 6], [5, 6, 0, 0], [0, 3, 5, 6], [0, 2, 5, 6]], mixo: [[0, 6, 3, 0], [0, 3, 6, 3], [0, 4, 3, 0]], hijaz: [[0, 0, 1, 0], [0, 3, 1, 0], [0, 1, 6, 0]], phrygian: [[0, 5, 1, 0], [0, 3, 1, 0], [5, 1, 0, 0]],
};

interface Mood {
  bpm: [number, number];
  beats?: number;
  scale: string;
  /** Notes of the tune, as semitones; all of the scale if left out. */
  tune?: number[];
  pads: [Inst, number][];
  hands: Inst;
  style: 'drift' | 'broken' | 'pulse' | 'waltz' | 'late';
  lead: Inst;
  /** Middle of the tune. */
  high: number;
  /** Share of phrases that are played at all. */
  talk: number;
  bass?: number;
  beat?: number;
  room: number;
  /** Fuller settings are played more softly. */
  soft?: number;
}

const YO = [0, 2, 5, 7, 9], IN = [0, 1, 5, 7, 8], PENTA = [0, 2, 4, 7, 9], MINOR5 = [0, 3, 5, 7, 10];

const MOODS: Record<string, Mood> = {
  field: { bpm: [62, 72], scale: 'major', tune: PENTA, pads: [['warm', 1]], hands: 'piano', style: 'broken', lead: 'piano', high: 76, talk: 0.75, room: 0.5 },
  dusk: { bpm: [54, 62], scale: 'dorian', pads: [['warm', 0.9], ['glass', 0.5]], hands: 'piano', style: 'drift', lead: 'bell', high: 79, talk: 0.6, room: 0.7 },
  sands: { bpm: [56, 64], scale: 'hijaz', pads: [['warm', 1.1]], hands: 'harp', style: 'drift', lead: 'flute', high: 74, talk: 0.65, room: 0.6 },
  ice: { bpm: [50, 58], scale: 'lydian', pads: [['choir', 0.8], ['glass', 0.8]], hands: 'bell', style: 'drift', lead: 'piano', high: 81, talk: 0.55, room: 0.9 },
  town: { bpm: [74, 84], scale: 'major', pads: [['warm', 0.8]], hands: 'keys', style: 'pulse', lead: 'piano', high: 76, talk: 0.75, bass: 0.7, beat: 0.45, room: 0.3, soft: 0.58 },
  neon: { bpm: [76, 84], scale: 'minor', pads: [['warm', 1.1]], hands: 'keys', style: 'late', lead: 'bell', high: 76, talk: 0.7, bass: 1, beat: 0.8, room: 0.4, soft: 0.55 },
  deep: { bpm: [46, 52], scale: 'dorian', pads: [['choir', 1], ['warm', 0.9]], hands: 'bell', style: 'drift', lead: 'harp', high: 72, talk: 0.45, room: 1 },
  space: { bpm: [44, 52], scale: 'lydian', pads: [['choir', 1.1], ['warm', 1], ['glass', 0.5]], hands: 'glass', style: 'drift', lead: 'piano', high: 76, talk: 0.45, room: 1 },
  moon: { bpm: [48, 54], scale: 'lydian', pads: [['choir', 0.9], ['glass', 0.6]], hands: 'piano', style: 'drift', lead: 'piano', high: 79, talk: 0.6, room: 0.9 },
  dome: { bpm: [72, 80], scale: 'dorian', pads: [['warm', 1], ['glass', 0.5]], hands: 'keys', style: 'late', lead: 'bell', high: 79, talk: 0.65, bass: 0.8, beat: 0.55, room: 0.6, soft: 0.6 },
  harbour: { bpm: [92, 104], beats: 3, scale: 'major', pads: [['choir', 0.8]], hands: 'harp', style: 'waltz', lead: 'mallet', high: 79, talk: 0.8, bass: 0.6, room: 0.7, soft: 0.8 },
};
/** What each culture brings to the music of its towns, by `Culture` in the engine. */
const FOLK: Partial<Mood>[] = [
  { scale: 'major', tune: YO, lead: 'koto' }, { scale: 'hijaz', tune: undefined, lead: 'harp' }, { scale: 'minor', tune: MINOR5, lead: 'flute' }, { scale: 'dorian', lead: 'harp' },
  { scale: 'mixo', lead: 'koto' }, { scale: 'major', lead: 'piano' }, { scale: 'major', tune: PENTA, lead: 'mallet' }, { scale: 'lydian', tune: PENTA, lead: 'mallet' },
];
const FOLK_NIGHT: Partial<Mood>[] = [
  { scale: 'phrygian', tune: IN, lead: 'koto' }, { scale: 'hijaz', lead: 'harp' }, { scale: 'minor', tune: MINOR5, lead: 'flute' }, { scale: 'minor', lead: 'harp' },
  { scale: 'dorian', lead: 'koto' }, { scale: 'minor', lead: 'bell' }, { scale: 'dorian', tune: MINOR5, lead: 'mallet' }, { scale: 'dorian', lead: 'mallet' },
];

/** Name of the mood that suits the place, with the culture in towns. */
export function moodOf(s: Scene): string {
  if (s.port < 0) return s.portKind < 2 ? 'harbour' : 'dome';
  if (s.moon) return 'moon';
  if (s.alt > 60_000) return 'space';
  if (s.alt < -2 && s.sea > 0) return 'deep';
  const night = s.sun < -0.03;
  if (s.tier >= 1 && s.depth > 0.05 && s.agl < 900) return (night ? 'neon:' : 'town:') + s.culture;
  if ([B.IceCap, B.Tundra, B.Alpine].includes(s.biome as 11)) return 'ice';
  if (night) return 'dusk';
  return [B.Dunes, B.Badlands, B.SaltPan, B.Oasis].includes(s.biome as 2) ? 'sands' : 'field';
}

interface Note { at: number; step: number; len: number }
/** A small tune over two bars: when, how far up or down from the note before, how long. */
function motif(beats: number): Note[] {
  const four = [[0, 1.5, 2, 4], [0, 1, 2, 3.5], [0.5, 1, 2, 5], [0, 3, 4, 4.5, 5], [1, 1.5, 2, 3, 4], [0, 2, 3, 6]], three = [[0, 2, 3], [0, 1, 2, 3], [0, 1.5, 2, 3, 5], [1, 2, 3, 4]];
  const at = pick(beats === 3 ? three : four);
  let from = 0;
  return at.map((t, i) => {
    // Mostly by step; a leap is answered in the other direction
    const step = i === 0 ? 0 : Math.abs(from) > 2 ? -Math.sign(from) : pick([1, 1, -1, -1, 2, -2, 3, -1]);
    from = step;
    return { at: t, step, len: (at[i + 1] ?? beats * 2) - t };
  });
}

interface Piece { name: string; mood: Mood; key: number; beat: number; way: [number[], number[]]; tunes: [Note[], Note[]]; plan: string; bar: number; t: number; voices: number[]; last: number; hold: number }

export class Music {
  private piece: Piece | null = null;
  private want = '';
  private since = 0;
  /** No music before this time. */
  private rest = 2.5;
  private lastKey = -1;

  constructor(private readonly m: Mixer) {}

  /** `Every so often`: call often enough, notes are placed a little ahead. */
  update(s: Scene | null, on: boolean) {
    const t = this.m.ctx.currentTime;
    if (s) {
      const now = moodOf(s);
      if (now !== this.want) { this.want = now; this.since = t; }
    }
    const p = this.piece;
    if (!on) { this.piece = null; this.rest = t + 1; return; }
    if (!p) {
      if (this.want && t >= this.rest && t - this.since > 2.5) this.begin(t);
      return;
    }
    // Moved on: let the bar ring out and turn to the new place
    if (this.want !== p.name && t - this.since > 7 && p.plan !== '-') { p.plan = '-'; }
    while (this.piece && p.t < t + 0.45) this.bar(p);
  }

  private begin(t: number) {
    const [kind, folk] = this.want.split(':'), base = MOODS[kind];
    const mood: Mood = folk === undefined || Number(folk) < 0 ? base : { ...base, ...(kind === 'neon' ? FOLK_NIGHT : FOLK)[Number(folk)] };
    // Everything that is needed, ready in time
    const need = [...mood.pads.map((x) => x[0]), mood.hands, mood.lead].flatMap((i) => ROOTS[i].filter((r) => r > 40 && r < 90).map((r) => i + r));
    if (mood.bass) need.push('piano33', 'piano40');
    if (mood.beat) need.push('kick', 'brush0', 'brush1', 'rim', 'shaker0', 'shaker1');
    if (need.map((n) => this.m.bank.get(n)).some((b) => !b)) return;
    let key: number;
    do key = pick([-4, -2, 0, 1, 3, 5]); while (key === this.lastKey);
    this.lastKey = key;
    const ways = WAYS[mood.scale], a = pick(ways), b = pick(ways.filter((x) => x !== a)), beats = mood.beats ?? 4;
    this.piece = {
      name: this.want, mood, key: 60 + key, beat: 60 / (mood.bpm[0] + Math.random() * (mood.bpm[1] - mood.bpm[0])), way: [a, b], tunes: [motif(beats), motif(beats)],
      plan: 'iiii' + 'aaaaaaaa' + 'aaaaaaaa' + 'bbbbbbbb' + 'aaaaaaaa' + 'oooo', bar: 0, t: t + 0.3, voices: [52, 57, 60, 64], last: mood.high, hold: 0,
    };
  }

  /** A sampled note, played as fast as its pitch needs. */
  private note(i: Inst, midi: number, at: number, vel: number, len = 0, pan = 0, room = 0.4) {
    const root = ROOTS[i].reduce((a, b) => (Math.abs(b - midi) < Math.abs(a - midi) ? b : a)), held = HELD.includes(i);
    const soft = clamp(vel, 0.05, 1);
    this.m.hit(i + root, {
      at: at + (held ? 0 : Math.random() * 0.018), gain: LEVEL[i] * soft * (this.piece?.mood.soft ?? 1), rate: 2 ** ((midi - root) / 12), pan, send: room * (held ? 0.35 : 0.55), to: this.m.music,
      // Struck gently, everything is rounder
      cut: held ? undefined : 900 + 7500 * soft ** 1.3 + (midi - 60) * 40,
      ...(held ? { len, attack: Math.min(len * 0.45, 2.6), release: 3.4 } : i === 'flute' && len ? { len, attack: 0.02, release: 0.5 } : {}),
    });
  }

  /** Steps of the scale above the key as a pitch. */
  private pitch(p: Piece, step: number) {
    const s = SCALES[p.mood.scale], n = s.length;
    return p.key + s[((step % n) + n) % n] + 12 * Math.floor(step / n);
  }

  private chord(p: Piece, root: number): number[] {
    const { scale } = p.mood;
    // A dominant without its pull; the home chord with an added ninth
    const shape = scale === 'major' && root === 4 ? [0, 3, 4, 8] : scale === 'hijaz' ? [0, 2, 4] : root === 0 ? [0, 2, 4, 8] : [0, 2, 4, 6];
    let out = shape.map((x) => this.pitch(p, root + x));
    const beside = (a: number, b: number) => [1, 11].includes((((a - b) % 12) + 12) % 12);
    // No half-tones side by side: beside a major seventh the root is left to the bass, otherwise the added note goes
    const top = out[out.length - 1], home = out[0];
    if (shape.length > 3 && out.slice(0, -1).some((x) => beside(x, top))) out = (top - home) % 12 === 11 ? out.slice(1) : out.slice(0, -1);
    return out;
  }

  /** Each voice goes to the nearest note of the next chord. */
  private lead(p: Piece, chord: number[]): number[] {
    const free = [...chord];
    const next = p.voices.map((v) => {
      if (!free.length) free.push(...chord);
      let best = 0, by = 99, note = v;
      free.forEach((c, i) => {
        const n = v + ((((c - v) % 12) + 18) % 12) - 6;
        if (n >= 48 && n <= 72 && Math.abs(n - v) < by) { by = Math.abs(n - v); best = i; note = n; }
      });
      free.splice(best, 1);
      return note;
    });
    p.voices = next.sort((a, b) => a - b);
    return p.voices;
  }

  private bar(p: Piece) {
    const { mood, beat, t } = p, beats = mood.beats ?? 4, len = beat * beats, part = p.plan[p.bar], slow = mood.style === 'drift' ? 2 : mood.style === 'waltz' ? 2 : 1;
    if (!part || p.plan === '-') {
      // Over. Silence belongs to it
      this.piece = null;
      this.rest = p.plan === '-' ? t + 2.5 : t + 40 + 40 * Math.random();
      return;
    }
    const way = p.way[part === 'b' ? 1 : 0], root = part === 'o' && p.bar > p.plan.length - 3 ? way[0] : way[Math.floor(p.bar / slow) % way.length];
    const fresh = p.bar % slow === 0, chord = this.chord(p, root);
    const full = part === 'i' ? 0.55 : part === 'o' ? 0.5 : part === 'b' ? 1 : 0.85, r = mood.room;
    if (fresh) {
      const v = this.lead(p, chord);
      for (const [pad, level] of mood.pads) for (const [k, n] of v.entries()) this.note(pad, pad === 'glass' ? n + 12 : n, t, level * (0.55 + 0.45 * full) * (k ? 0.8 : 1), len * slow * 0.96, (k - 1.5) * 0.25, r);
    }
    const low = (() => { let n = this.pitch(p, root); while (n > 47) n -= 12; return n; })(), v = p.voices, swing = mood.style === 'late' ? 0.14 * beat : 0;
    const strike = (n: number, b: number, vel: number, pan = 0) => this.note(mood.hands, n, t + b * beat + (b % 1 === 0.5 ? swing : 0), vel * full, HELD.includes(mood.hands) ? len * 0.6 : 0, pan, r);
    const bass = (n: number, b: number, vel: number) => this.note('piano', n, t + b * beat, vel * (mood.bass ?? 0.6) * full, 0, 0, r * 0.4);
    if (mood.style === 'drift') {
      if (fresh) bass(low, 0, 0.45);
      const up = [...v, v[1] + 12];
      for (const b of fresh ? [0.5, 1.5, 3] : [1, 2.5]) if (chance(0.72)) strike(pick(up) + (chance(0.35) ? 12 : 0), b, 0.22 + 0.16 * Math.random(), Math.random() * 0.8 - 0.4);
    } else if (mood.style === 'broken') {
      bass(low, 0, 0.42);
      const up = [v[0], v[2], v[3], v[1] + 12, v[3], v[2]];
      for (let i = 0; i < 6; i++) if (i < 1 || chance(part === 'i' ? 0.5 : 0.8)) strike(up[i], 0.5 + i * 0.5, 0.24 + 0.10 * Math.sin(i * 1.3) + 0.06 * Math.random(), (i % 3 - 1) * 0.22);
    } else if (mood.style === 'waltz') {
      bass(low, 0, 0.5);
      for (const b of [1, 2]) for (const n of v.slice(1)) strike(n + (b === 2 && n === v[1] ? 12 : 0), b, 0.24 + 0.05 * Math.random(), (n - 60) * 0.02);
      if (chance(0.4)) strike(v[3] + 12, 2.5, 0.2, 0.3);
    } else {
      const late = mood.style === 'late', hits = late ? pick([[0, 1.5, 3], [0, 2.5], [0.5, 2, 3.5]]) : pick([[0, 1.5, 2.5], [0, 2], [0.5, 1.5, 3]]);
      for (const b of hits) for (const [k, n] of v.entries()) this.note(mood.hands, n, t + b * beat + (b % 1 ? swing : 0) + k * 0.012, (0.30 + 0.08 * Math.random()) * full * (b ? 0.8 : 1), 0, (k - 1.5) * 0.18, r);
      bass(low, 0, 0.62);
      if (chance(0.7)) bass(chance(0.5) ? low : low + 7, late ? 2.5 : 2, 0.42);
    }
    if (mood.beat && part !== 'i' && part !== 'o') {
      const g = mood.beat, drum = (n: string, b: number, vel: number, pan = 0) => this.m.hit(n, { at: t + b * beat + (b % 1 === 0.5 ? swing : 0), gain: vel * g * (mood.soft ?? 1), pan, to: this.m.music, send: 0.08, cut: 7500 });
      drum('kick', 0, 0.16); drum('kick', pick([2, 2.5]), 0.12);
      for (const b of [1, 3]) drum(chance(0.8) ? 'brush' + (b >> 1) : 'rim', b, 0.050, 0.08);
      for (let b = 0.5; b < 4; b++) if (chance(0.85)) drum('shaker' + (Math.floor(b) & 1), b, 0.017 + 0.008 * Math.random(), -0.25);
    }
    // The tune, in pairs of bars: said, said again, then left to ring
    if (p.bar % 2 === 0 && part !== 'i') {
      const turn = (p.bar >> 1) % 4, silent = part === 'o' ? turn % 2 === 1 : turn === 3 ? chance(0.65) : !chance(mood.talk);
      if (!silent) this.sing(p, part === 'b' ? p.tunes[1] : p.tunes[0], chord, way, turn, slow, full, swing);
    }
    p.bar++;
    p.t += len;
  }

  private sing(p: Piece, tune: Note[], chord: number[], way: number[], turn: number, slow: number, full: number, swing: number) {
    const { mood } = p, beats = mood.beats ?? 4, set = mood.tune ?? SCALES[mood.scale], line: number[] = [];
    for (let n = mood.high - 11; n <= mood.high + 11; n++) if (set.includes((((n - p.key) % 12) + 12) % 12)) line.push(n);
    const over = (b: number) => (b >= beats && slow === 1 ? this.chord(p, way[(p.bar + 1) % way.length]) : chord);
    const near = (n: number) => line.reduce((a, _, i) => (Math.abs(line[i] - n) < Math.abs(line[a] - n) ? i : a), 0);
    const agrees = (n: number, c: number[]) => c.some((x) => (((n - x) % 12) + 12) % 12 === 0);
    // A half-tone above a note of the chord would grate
    const grates = (n: number, c: number[]) => !agrees(n, c) && c.some((x) => (((n - x) % 12) + 12) % 12 === 1);
    let i = near(mood.high + (turn === 1 ? 2 : turn === 2 ? -2 : 0));
    const notes = turn === 2 ? tune.slice(0, Math.max(2, tune.length - 1)) : tune;
    notes.forEach((q, k) => {
      i = clamp(i + q.step, 0, line.length - 1);
      const c = over(q.at), last = k === notes.length - 1, long = q.len >= 1.5 || k === 0 || last;
      const fits = (n: number) => (long ? agrees(n, c) : !grates(n, c));
      for (const d of [0, 1, -1, 2, -2, 3, -3]) if (line[i + d] !== undefined && fits(line[i + d])) { i += d; break; }
      const vel = (0.40 + 0.12 * Math.random() + (k === 0 ? 0.05 : 0)) * full * (turn === 1 ? 0.9 : 1), at = p.t + q.at * p.beat + (q.at % 1 === 0.5 ? swing : 0);
      this.note(mood.lead, line[i], at, vel, q.len * p.beat * 0.92, 0.12, mood.room * 1.2);
      // An answer from far off
      if (last && mood.room > 0.6 && chance(0.5)) this.note('bell', line[i] + 12, at + p.beat * 1.5, vel * 0.3, 0, -0.4, 1);
    });
  }
}
