// Turns what the engine reports into effects: weather, water, animals, towns, steps and vehicles.
import { Loop, Mixer } from './mixer';
import type { Hit } from './mixer';
import { B } from './state';
import type { Scene } from './state';

const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (a: number, b: number, x: number) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const pick = <T>(a: readonly T[]) => a[Math.floor(Math.random() * a.length)];
/** `FlightMode` in the engine. */
const M = { fly: 0, plane: 1, buggy: 2, voyage: 3, walk: 4, hop: 5, ship: 6, sub: 7, space: 8 };
const F = { Grocery: 2, Restaurant: 4, Market: 5, Office: 0, Bank: 1, Factory: 8, Warehouse: 9, Cafe: 10, Bar: 13, Arcade: 14, School: 17 };

/** Birds by country: names, usual seconds between two songs. */
const BIRDS: Partial<Record<number, [string[], number]>> = {
  [B.Woods]: [['bird_a0', 'bird_a1', 'bird_b0', 'bird_b1', 'bird_c0', 'cuckoo'], 3.2], [B.Autumn]: [['bird_a0', 'bird_b2', 'crow'], 6], [B.Meadow]: [['bird_b0', 'bird_b1', 'bird_b2', 'bird_c1'], 4],
  [B.Blossom]: [['warbler', 'bird_b0', 'bird_a1'], 4.5], [B.Bamboo]: [['warbler', 'bird_c0', 'bird_b2'], 6], [B.Taiga]: [['bird_a1', 'bird_c1', 'crow'], 8], [B.Rainforest]: [['jungle0', 'jungle1', 'bird_c0', 'bird_b1', 'squawk0'], 2.6],
  [B.LakeShore]: [['bird_b0', 'bird_c1', 'bird_a0'], 5], [B.Marsh]: [['bird_b2', 'bird_c0'], 6], [B.Oasis]: [['bird_b0', 'bird_b1'], 6], [B.Savanna]: [['bird_b1', 'jungle1', 'bird_a1'], 8], [B.Mangrove]: [['jungle0', 'bird_b2'], 6],
};
/** Voices of the animals by `Beast` in the engine: sample, gain, playback rate, seconds between calls. */
const VOICES: Record<number, [string, number, number, number]> = {
  0: ['neigh', 0.5, 1.5, 22], 2: ['elephant', 0.9, 1, 24], 3: ['roar', 1, 1, 20], 5: ['grunt', 0.7, 0.85, 20], 6: ['grunt', 1, 0.7, 14], 7: ['low', 0.7, 0.8, 22], 8: ['low', 0.8, 0.7, 20], 9: ['neigh', 0.7, 1, 24],
  11: ['low', 0.7, 0.9, 28], 12: ['grunt', 0.4, 1.3, 20], 15: ['howl', 0.7, 1, 30], 16: ['grunt', 0.7, 0.9, 24], 17: ['grunt', 0.8, 0.75, 24], 18: ['grunt', 0.5, 1.6, 12], 19: ['bleat', 0.5, 1, 14], 23: ['honk', 0.5, 0.7, 5],
  24: ['bark', 0.7, 0.9, 10], 26: ['honk', 0.5, 1.1, 6], 31: ['hoot', 0.7, 1, 14], 32: ['eagle', 0.6, 1, 18], 33: ['squawk1', 0.6, 1, 7], 46: ['dolphin', 0.5, 1, 12], 47: ['dolphin', 0.5, 0.55, 14], 48: ['whale0', 1, 1, 17], 49: ['codas', 0.8, 1, 9],
};
const SWIMMER = 46;

export class Ambience {
  private readonly loops = new Map<string, Loop>();
  private readonly cars = new Map<number, { loop: Loop; d: number; seen: number; gone: number }>();
  private readonly due = new Map<string, number>();
  private s: Scene | null = null;
  private was: Scene | null = null;
  private foot = 0;
  private fall = 0;
  private stood = true;
  private rail = 0;
  private gong = 0;
  /** How much the effects have to say, so that the music can step back. */
  busy = 0;

  constructor(private readonly m: Mixer) {}

  private loop(id: string, gain: number, o: Parameters<Loop['set']>[1] = {}, inside = false, name = id, send = 0) {
    let l = this.loops.get(id);
    if (!l) {
      if (gain <= 0.0012) return;
      this.loops.set(id, (l = new Loop(this.m, name, inside ? this.m.inside : this.m.outside, send)));
    }
    l.set(gain, o);
  }

  /** True now and then, on average every `mean` seconds. */
  private sometimes(key: string, mean: number): boolean {
    const t = this.m.ctx.currentTime, at = this.due.get(key);
    const next = () => this.due.set(key, t + mean * (0.35 + 1.3 * Math.random()));
    if (at === undefined) {
      this.due.set(key, t + mean * Math.random());
      return false;
    }
    // Been away for long
    if (t > at + mean * 3) { next(); return false; }
    if (t < at) return false;
    next();
    return true;
  }

  /** From somewhere out there: softer and duller with the distance. */
  private far(name: string, gain: number, d: number, near: number, pan: number, o: Hit = {}) {
    this.m.hit(name, { gain: (gain * near) / (near + d), pan, cut: 14000 / (1 + d / (near * 8)), send: 0.25 + 0.5 * smooth(20, 250, d), ...o });
  }

  /** Every frame: steps and landings have to be on time. `gait` as from the engine. */
  frame(gait: ArrayLike<number>) {
    const { s, m } = this;
    if (!s) return;
    const [stride, up, ground, splash] = [gait[0], gait[1], gait[2] > 0, gait[3]];
    if (splash > 2.5 && this.sometimesOnce('splash', 0.6)) m.hit('splash', { gain: clamp(splash / 14, 0.15, 0.7), to: m.inside });
    const foot = Math.floor(stride / Math.PI);
    if (s.mode === M.walk && !s.riding && !s.boarding) {
      const kind = this.footing(s);
      if (ground && foot !== this.foot && s.walk > 0.35) {
        const run = smooth(2, 5, s.walk);
        m.hit(`step_${kind}${Math.floor(Math.random() * 4)}`, { gain: (kind === 'dull' ? 0.30 : 0.15) * (0.75 + 0.35 * Math.random()) * (1 + run * 0.7), rate: 0.93 + 0.14 * Math.random(), pan: foot ? 0.07 : -0.07, to: m.inside, send: s.room >= 0 || s.port < 0 ? 0.10 : 0.015 });
      }
      if (ground && !this.stood && this.fall < -2) m.hit(`step_${kind}0`, { gain: clamp(-this.fall / 40, 0.12, 0.30), rate: 0.75, to: m.inside });
      this.stood = ground;
      this.fall = ground ? 0 : up;
    }
    this.foot = foot;
    // Rail joints and the bell of the crossing keep their own time
    const t = m.ctx.currentTime, tr = s.trains[0];
    if (tr && tr.v > 1.5 && tr.d < 160 && t >= this.rail) {
      const aboard = s.riding === 3;
      this.far('clack', aboard ? 0.16 : 0.34, aboard ? 0 : tr.d, 14, tr.pan, { rate: 0.94 + 0.08 * Math.random(), ...(aboard ? { to: m.inside, cut: 900, send: 0 } : {}) });
      this.rail = t + clamp(11.4 / tr.v, 0.42, 3);
    }
    if (s.bellRings && s.bell < 220 && t >= this.gong) {
      this.far('gong', 0.15, s.bell, 16, s.bellPan, { rate: (Math.round(t / 0.42) & 1) ? 1 : 0.945 });
      this.gong = t + 0.42;
    }
  }

  private sometimesOnce(key: string, pause: number) {
    const t = this.m.ctx.currentTime;
    if (t < (this.due.get(key) ?? 0)) return false;
    this.due.set(key, t + pause);
    return true;
  }

  private footing(s: Scene): string {
    if (s.moon) return s.port < 0 ? 'metal' : 'dull';
    if (s.swims) return 'wade';
    if (s.footing === 3) return 'metal';
    if (s.footing === 2) return 'floor';
    if (s.footing === 1) return 'stone';
    if (s.snow > 0.4 || s.biome === B.IceCap || (s.biome === B.Tundra && s.snow > 0.1)) return 'snow';
    if (s.biome === B.Beach || s.biome === B.Dunes || s.biome === B.SaltPan || s.biome === B.Oasis) return 'sand';
    if (s.biome === B.Badlands || s.biome === B.Volcanic || s.biome === B.Alpine) return 'stone';
    return 'grass';
  }

  /** A few times a second. */
  update(s: Scene) {
    const { m } = this, w = this.was ?? s, t = m.ctx.currentTime;
    this.s = s;
    const earth = !s.moon && s.alt < 60_000, wet = earth && s.alt < -0.4 && s.sea > 0, cabin = [M.plane, M.buggy, M.sub, M.space].includes(s.mode);
    const air = s.moon ? 0 : Math.exp(-Math.max(0, s.alt - 1500) / 9000) * (1 - smooth(35_000, 60_000, s.alt));
    const under = s.room >= 0 || s.riding > 0;
    m.surround(wet ? 420 : s.room >= 0 ? 620 : s.riding ? 900 : cabin ? 5200 : 18000, air * (wet ? 0.35 : s.room >= 0 ? 0.45 : s.riding ? 0.55 : 1));
    const day = smooth(-0.06, 0.10, s.sun), night = 1 - day, low = 1 - smooth(40, 420, s.agl), dry = 1 - clamp(s.rain * 1.3), land = earth && !wet ? 1 : 0;
    const is = (...b: number[]) => b.includes(s.biome);
    const wild = 1 - smooth(-0.15, 0.35, s.depth) * (s.tier >= 0 ? 1 : 0) * 0.8;

    // Air
    const bare = is(B.Alpine, B.Tundra, B.IceCap, B.Dunes, B.SaltPan, B.Steppe, B.Badlands) ? 1 : 0;
    const flying = s.mode === M.fly || s.mode === M.hop || s.mode === M.voyage;
    const rush = s.mode === M.walk ? smooth(8, 50, -this.fall) : s.mode === M.space ? 0.5 * smooth(20, 400, s.speed) : flying ? 0.75 * smooth(10, 500, s.speed) : smooth(12, 140, s.speed);
    const lee = 1 - 0.55 * (s.tier >= 0 ? smooth(-0.1, 0.4, s.depth) * low : 0);
    const breeze = lee * land * (0.045 + 0.06 * bare + 0.07 * smooth(60, 1500, s.agl) + 0.16 * Math.max(s.snow * 0.5, s.rain * 0.25)) + (s.sand > 0.05 ? 0.20 * s.sand : 0);
    this.loop('wind', air > 0.004 ? breeze + 0.22 * rush : 0, { rate: 0.85 + 0.45 * rush + 0.15 * bare, cut: 800 + 2400 * rush + 500 * bare });
    this.loop('hissing', land * (0.09 * s.sand * low + 0.05 * rush * rush), { cut: 3800 }, false, 'leaves');
    const leafy = is(B.Woods, B.Autumn, B.Bamboo, B.Rainforest, B.Blossom, B.Taiga, B.Mangrove) ? 1 : is(B.Meadow, B.LakeShore, B.Marsh, B.Savanna) ? 0.5 : 0.08;
    this.loop('leaves', land * low * 0.032 * leafy * wild, { cut: is(B.Bamboo) ? 5200 : 3600 });
    const below = 1 - smooth(1500, 3000, s.agl);
    this.loop('rain', land * below * s.rain * (under || cabin ? 0.06 : 0.17), { cut: 5500 });
    this.loop('roof', land * below * s.rain * (under || cabin ? 0.12 : 0), { cut: cabin ? 2500 : 1200 }, true);
    if (s.flash > 0.35 && w.flash <= 0.35 && this.sometimesOnce('thunder', 3)) m.hit(pick(['thunder0', 'thunder1']), { gain: 0.16 + 0.16 * Math.random(), at: t + 0.5 + 2.5 * Math.random(), rate: 0.85 + 0.25 * Math.random(), pan: Math.random() - 0.5, send: 0.2 });

    // Water
    const lowSea = 1 - smooth(60, 500, s.agl);
    this.loop('surf', land * lowSea * 0.24 * (s.shore < 1e8 ? 1 / (1 + (s.shore / 55) ** 1.4) : 0), { pan: s.shorePan * smooth(10, 120, s.shore) * 0.6, cut: 5000 / (1 + s.shore / 120) });
    this.loop('lapping', land * lowSea * (s.sea > 0.8 && s.shore > 100 ? 0.05 : 0), { rate: 0.6, cut: 1200 }, false, 'wash');
    this.loop('stream', land * low * 0.085 * smooth(0.15, 0.8, s.river) * wild * smooth(1000, 2200, s.falls), { cut: 3000 });
    this.loop('falls', land * 0.30 / (1 + (s.falls / 480) ** 1.5), { pan: s.fallsPan * smooth(60, 500, s.falls) * 0.7, cut: 450 + 3200 / (1 + s.falls / 350) });
    this.loop('volcano', land * 0.28 / (1 + (s.volcano / 1400) ** 2), { rate: 0.42, cut: 260 }, false, 'falls');
    this.loop('deep', wet ? 0.17 : 0, { rate: 1 - 0.25 * smooth(-100, -1500, s.alt), cut: 2400 - 1700 * smooth(-10, -400, s.alt) }, true);

    // Living things
    if (land && low > 0.1) {
      const birds = BIRDS[s.biome];
      if (birds && s.falls > 1800 && day * dry > 0.4 && this.sometimes('bird', birds[1])) this.far(pick(birds[0]), 0.065 * low * wild, 20 + 60 * Math.random(), 60, Math.random() * 1.6 - 0.8, { rate: 0.92 + 0.16 * Math.random(), send: 0.35 });
      if (is(B.Woods, B.Taiga, B.Autumn, B.Bamboo, B.Blossom) && night > 0.6 && this.sometimes('owl', 17)) this.far('owl', 0.16 * low * wild, 60, 60, Math.random() - 0.5, { send: 0.6 });
      if (s.shore < 260 && day > 0.5 && !is(B.Dunes, B.IceCap) && this.sometimes('gull', 8)) this.far(pick(['gull0', 'gull1', 'gull2']), 0.13 * low, 40 + s.shore * 0.5, 60, Math.random() * 1.4 - 0.7, { rate: 0.9 + 0.2 * Math.random() });
    }
    const warm = is(B.Woods, B.Meadow, B.Rainforest, B.Bamboo, B.Marsh, B.LakeShore, B.Savanna, B.Oasis, B.Mangrove, B.Blossom, B.Autumn, B.Beach);
    this.loop('crickets', land * low * low * night * dry * (warm ? 0.026 : 0) * (0.35 + 0.65 * wild));
    this.loop('cicada', land * low * low * day * dry * (is(B.Rainforest) ? 0.016 : is(B.Savanna, B.Bamboo) ? 0.008 : 0) * wild);
    this.loop('frogs', land * low * low * night * (is(B.Marsh, B.LakeShore, B.Rainforest, B.Mangrove) ? 0.05 : 0) * wild);
    for (const b of s.beasts) {
      const v = VOICES[b.kind], sea = b.kind >= SWIMMER;
      if (!v || b.d > (sea ? 900 : 420) || (sea && !wet && b.kind !== SWIMMER) || (b.kind === 15 && night < 0.5)) continue;
      if (this.sometimes('beast' + b.kind, v[3])) this.far(v[0], 0.42 * v[1], b.d, sea ? 160 : 30, b.pan, { rate: v[2] * (0.92 + 0.16 * Math.random()), ...(sea && wet ? { to: m.inside, cut: 2200, send: 0.7 } : {}) });
    }

    // Towns
    const inTown = land * (s.tier >= 0 ? smooth(-0.1, 0.35, s.depth) : 0), awake = 0.35 + 0.65 * smooth(5, 8, s.hour) * (1 - 0.7 * smooth(22, 24, s.hour));
    this.loop('city', inTown * [0.01, 0.035, 0.065, 0.09][clamp(s.tier, 0, 3)] * awake * (1 - smooth(150, 1400, s.agl)));
    const chat = s.room >= 0 ? clamp(s.roomFolk / 10) * ([F.Restaurant, F.Market, F.Cafe, F.Bar, F.Arcade].includes(s.room) ? 0.13 : 0.05) : 0;
    this.loop('street', land * clamp(s.folk / 24) * 0.12 * (1 - smooth(10, 45, s.agl)), {}, false, 'crowd');
    this.loop('room', chat + (s.riding >= 2 ? 0.035 : 0), { cut: 2200 }, true, 'crowd', 0.05);
    this.loop('hum', s.room >= 0 ? 0.045 : 0, { cut: 500, rate: 1.2 }, true, 'city');
    this.loop('typing', s.room === F.Office || s.room === F.Bank ? 0.05 * clamp(s.roomFolk / 4) : 0, { cut: 5000 }, true);
    this.loop('machine', s.room === F.Factory ? 0.16 : s.room === F.Warehouse ? 0.05 : 0, {}, true, 'machine', 0.1);
    this.loop('arcade', s.room === F.Arcade ? 0.09 : 0, {}, true);
    if ([F.Restaurant, F.Cafe, F.Bar].includes(s.room) && s.roomFolk && this.sometimes('clink', 2.4)) m.hit(pick(['clink0', 'clink1', 'clink2']), { gain: 0.05 + 0.05 * Math.random(), pan: Math.random() * 1.4 - 0.7, rate: 0.85 + 0.3 * Math.random(), to: m.inside, send: 0.15 });
    if (s.doorOpen > 0.02 && w.doorOpen <= 0.02 && s.door < 16 && w.door < 1e8) this.far('slide', 0.22, s.door, 6, s.doorPan, { to: m.inside, send: 0.05 });
    if (s.quayKind === 0 && s.quay < 1500 && land && this.sometimes('horn', 75)) this.far('horn', 0.22, s.quay, 260, s.quayPan, { rate: 0.85 + 0.3 * Math.random(), send: 0.6 });
    this.traffic(s, land, t);

    // The player's own vehicle
    this.vehicle(s, w, wet, air, t);
    if (s.shaping && !w.shaping) m.hit('servo', { gain: 0.26, to: m.inside, send: 0.05 });
    if (s.hatch > 0.03 && w.hatch <= 0.03) m.hit('hiss', { gain: 0.16, to: m.inside });
    if (s.hatch <= 0.03 && w.hatch > 0.03) m.hit('thud', { gain: 0.24, to: m.inside });
    if (!s.riding !== !w.riding && s.riding !== 3 && w.riding !== 3) m.hit('thud', { gain: 0.2, to: m.inside });

    // The big halls of the ports have a voice of their own
    this.loop('harbour', s.port < 0 ? 0.07 : 0, { cut: 700, rate: 0.8 }, true, 'city');
    this.loop('canal', s.port < 0 && s.portKind < 2 ? 0.05 : 0, { cut: 2600 }, true, 'stream');
    this.loop('visitors', s.port < 0 ? 0.03 : 0, { cut: 1500, rate: 0.95 }, true, 'crowd', 0.25);
    this.was = s;
  }

  private traffic(s: Scene, land: number, t: number) {
    const { m } = this;
    for (const c of land ? s.cars : []) {
      let v = this.cars.get(c.id);
      if (!v) {
        if (this.cars.size > 6 || c.d > 90) continue;
        this.cars.set(c.id, (v = { loop: new Loop(m, 'tyres', m.outside), d: c.d, seen: t, gone: 0 }));
      }
      const dt = t - v.seen, near = dt > 0.02 ? clamp((v.d - c.d) / dt, -40, 40) : 0, big = c.kind === 1 || c.kind === 2;
      [v.d, v.seen] = [c.d, t];
      const g = 0.19 * smooth(0.4, 13, c.v) * (big ? 1.4 : 1) * (5 / (5 + c.d));
      v.loop.set(g, { rate: (big ? 0.62 : 0.8) * (0.8 + c.v * 0.022) * (1 + near / 340), pan: c.pan, cut: 600 + c.v * 150 });
    }
    for (const [id, v] of this.cars) {
      if (v.seen === t) continue;
      v.loop.set(0);
      if (t - v.seen > 2.5) { v.loop.stop(); this.cars.delete(id); }
    }
    const tr = land ? s.trains[0] : undefined, aboard = s.riding === 3, was = this.was?.trains.find((x) => x.id === tr?.id);
    this.loop('train', tr && !aboard ? 0.38 * smooth(0.5, 16, tr.v) * (13 / (13 + tr.d)) : 0, { rate: 0.7 + (tr?.v ?? 0) * 0.02, pan: tr?.pan, cut: 5000 / (1 + (tr?.d ?? 0) / 120) }, false, 'rails');
    this.loop('carriage', aboard && tr ? 0.035 + 0.12 * smooth(0.5, 18, tr.v) : 0, { rate: 0.6 + (tr?.v ?? 0) * 0.018, cut: 700 }, true, 'rails');
    if (tr && was && tr.doors > 0.02 && was.doors <= 0.02 && tr.d < 45) {
      this.far('chime', 0.12, tr.d, 15, tr.pan, aboard ? { to: m.inside } : {});
      this.far('slide', 0.2, tr.d, 8, tr.pan, { at: t + 0.25, ...(aboard ? { to: m.inside } : {}) });
    }
  }

  private vehicle(s: Scene, w: Scene, wet: boolean, air: number, t: number) {
    const { m } = this, on = (k: number) => (s.mode === k && !s.boarding ? 1 : 0), th = clamp(Math.abs(s.thrust));
    // Where there is no air, only what comes through the hull
    const hull = (f: number) => (air < 0.05 ? Math.min(f, 420) : f);
    const car = on(M.buggy), riding = s.riding === 1 || s.riding === 2 ? 1 : 0, big = s.riding === 2;
    this.loop('engine', car * (0.13 + 0.15 * th) + riding * (0.05 + 0.06 * smooth(0, 14, s.walk)), {
      rate: car ? clamp(s.rpm / 1500, 0.55, 4.6) : (big ? 0.55 : 0.75) + s.walk * 0.05, cut: hull(car ? 380 + s.rpm * 0.22 + th * 1700 : big ? 340 : 480), ease: 0.08,
    }, true);
    this.loop('turbo', car * (s.boost ? 0.022 : 0), { rate: clamp(s.rpm / 5200, 0.5, 1.5), cut: hull(5000) }, true, 'whine');
    const roll = car * s.grounded + riding + on(M.plane) * s.grounded, v = riding ? s.walk : s.speed;
    this.loop('road', roll * 0.11 * smooth(1, 38, v) * (s.moon ? 0.4 : 1), { rate: (s.paved || riding ? 0.75 : 0.45) + v * 0.011, cut: hull(s.paved || riding ? 1200 + v * 30 : 800) }, true, 'tyres');
    this.loop('screech', car * s.grounded * s.paved * 0.20 * smooth(0.42, 0.95, s.slip) * smooth(3, 10, s.speed) * (s.moon ? 0 : 1), { rate: 0.9 + 0.25 * s.slip, ease: 0.07 }, true);
    if (car && Math.abs(s.jolt) > 1.1 && this.sometimesOnce('jolt', 0.3)) m.hit('thud', { gain: clamp(Math.abs(s.jolt) * 0.05, 0.05, 0.25), rate: 0.8 + 0.3 * Math.random(), to: m.inside });

    const plane = on(M.plane);
    this.loop('jet', plane * (0.06 + 0.12 * th), { rate: 0.75 + 0.4 * th, cut: hull(450 + 1300 * th) }, true);
    this.loop('spool', plane * 0.018 * (0.5 + th), { rate: 0.6 + 0.55 * th, cut: 4000 }, true, 'whine');
    const ship = on(M.ship), sub = on(M.sub), space = on(M.space);
    this.loop('burner', plane * (s.boost ? 0.15 : 0) + space * (0.02 + 0.07 * th + (s.boost ? 0.09 : 0)) * (s.grounded ? 0.3 : 1), { rate: plane ? 0.6 : 0.5 + 0.2 * th, cut: hull(plane ? 1500 : 380 + 900 * th) }, true, 'jet');
    if (plane && s.stall && this.sometimesOnce('stall', 0.7)) m.hit('open', { gain: 0.12, rate: 0.8, to: m.inside });
    this.loop('diesel', ship * (0.12 + 0.16 * th), { rate: 0.7 + 0.85 * th + (s.boost ? 0.2 : 0), cut: 420 + 900 * th }, true);
    this.loop('wake', ship * (0.03 + 0.14 * smooth(0.5, 14, s.speed)) * s.afloat + sub * (wet ? 0 : 0.07), { rate: 0.75 + 0.02 * Math.min(s.speed, 25), cut: 1400 + 110 * Math.min(s.speed, 25) }, true, 'wash');
    this.loop('motor', sub * (0.10 + 0.10 * th), { rate: 0.8 + 0.4 * th + (s.boost ? 0.15 : 0), cut: 900 }, true);
    if (sub && wet && s.alt < -5 && this.sometimesOnce('sonar', 15)) m.hit('sonar', { gain: 0.075, to: m.inside, send: 0.5 });
    // A quiet chord that rises with the thrust
    const away = s.mode === M.hop || s.mode === M.voyage ? 1 : 0;
    this.loop('drive', space * (0.085 + 0.06 * th) + away * 0.05, { rate: 0.89 + 0.30 * th + (s.boost ? 0.15 : 0), cut: space ? 700 + 1300 * th : 500, ease: 0.5 }, true, 'drive', 0.12);
    if (space && w.mode === s.mode) {
      if (Math.abs(s.legs - w.legs) > 0.002 && this.sometimesOnce('legs', 4)) m.hit('servo', { gain: 0.12, rate: 1.2, to: m.inside });
      if (s.grounded && !w.grounded) { m.hit('thud', { gain: 0.4, rate: 0.7, to: m.inside }); m.hit('hiss', { gain: 0.14, at: t + 0.15, to: m.inside }); }
    }
    this.busy = clamp((car + plane + space * 0.6) * (0.35 + 0.65 * th) + ship * 0.4 + clamp(0.8 - s.falls / 700));
  }
}
