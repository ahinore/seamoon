// Every sound of the game, computed: no recordings anywhere.
import { TAU, addRound, clamp, dice, ensemble, highpass, hz, lowpass, mix, noiseRing, pink, ring, smooth, Svf, toPeak, toRms, wander } from './dsp';
import type { Dice } from './dsp';
import { ROOTS } from './notes';

/** A sum of decaying sines, `[frequency, level, seconds to -60 dB]`. */
function strikes(rate: number, sec: number, parts: [number, number, number][], attack: number, r: Dice): Float32Array {
  const n = Math.floor(rate * sec), out = new Float32Array(n);
  for (const [f, a, t60] of parts) {
    if (f > rate * 0.45) continue;
    const w = (TAU * f) / rate, d = Math.exp(-6.9 / (t60 * rate));
    const cr = Math.cos(w) * d, ci = Math.sin(w) * d, p = r() * TAU;
    let x = Math.cos(p) * a, y = Math.sin(p) * a;
    for (let i = 0; i < n; i++) { out[i] += y; const t = x * cr - y * ci; y = x * ci + y * cr; x = t; }
  }
  const up = Math.max(1, attack * rate), end = rate * 0.25;
  for (let i = 0; i < n; i++) out[i] *= Math.min(1, i / up) * Math.min(1, (n - i) / end);
  return out;
}

function thump(rate: number, out: Float32Array, f: number, level: number, sec: number, r: Dice) {
  const l = lowpass(rate, f), l2 = lowpass(rate, f);
  for (let i = 0; i < Math.min(out.length, rate * sec * 5); i++) out[i] += l2(l(r() * 2 - 1)) * level * Math.exp(-i / (rate * sec)) * Math.min(1, i / (rate * 0.002));
}

/** Felt piano: stiff strings, two to a note and not quite in tune, and the thud of a soft hammer. */
function piano(rate: number, m: number, r: Dice) {
  const f0 = hz(m), parts: [number, number, number][] = [], long = clamp(11 - (m - 33) * 0.13, 2.2, 11);
  const sec = clamp(long * 0.75, 2.2, 6);
  for (let k = 1; k <= 18; k++) {
    const f = k * f0 * Math.sqrt(1 + (0.00022 + (m > 70 ? 0.0006 : 0)) * k * k);
    const a = Math.exp(-(k - 1) * (0.42 + (m - 33) * 0.009)) * (0.35 + Math.abs(Math.sin((Math.PI * k) / 7.4)));
    const t = long / (1 + 0.32 * (k - 1));
    for (const c of [-0.55, 0.62]) parts.push([f * 2 ** (c / 1200), a * 0.42, t * 0.35], [f * 2 ** ((c * 0.4) / 1200), a * 0.2, t]);
  }
  const out = strikes(rate, sec, parts, 0.007, r);
  thump(rate, out, 260, 1.1, 0.018, r);
  return [out];
}

/** Electric piano: a tine and the bar it shakes. */
function keys(rate: number, m: number, r: Dice) {
  const n = Math.floor(rate * 4), out = new Float32Array(n), w = (TAU * hz(m)) / rate, long = clamp(3.4 - (m - 40) * 0.035, 1.1, 3.4);
  for (let i = 0; i < n; i++) {
    const t = i / rate, e = Math.exp(-t / (long * 0.42));
    const tine = Math.sin(w * 14 * i) * 0.16 * Math.exp(-t * 16);
    out[i] = Math.sin(w * i + (1.05 * Math.exp(-t * 2.2) + 0.12) * Math.sin(w * i) + tine) * e + 0.10 * Math.sin(w * 2.003 * i) * Math.exp(-t * 3);
    out[i] *= Math.min(1, i / (rate * 0.003)) * Math.min(1, (n - i) / (rate * 0.3));
  }
  thump(rate, out, 500, 0.25, 0.008, r);
  return [out];
}

/** A plucked string, after Karplus and Strong. */
function pluck(rate: number, m: number, bright: number, long: number, spot: number, r: Dice) {
  const sec = clamp(long, 1.5, 4.5), n = Math.floor(rate * sec), out = new Float32Array(n);
  const f = hz(m), damp = clamp(0.5 - bright * 0.42, 0.04, 0.5), period = rate / f - damp, len = Math.floor(period - 0.3), frac = period - len;
  const line = new Float32Array(len + 2), soft = lowpass(rate, 900 + bright * 7000);
  for (let i = 0; i < len; i++) line[i] = soft(r() * 2 - 1);
  // Plucked at one spot, some harmonics are missing
  const gap = Math.max(1, Math.round(len * spot)), was = line.slice(0, len);
  for (let i = 0; i < len; i++) line[i] -= was[(i + gap) % len] * 0.8;
  const keep = 10 ** (-3 / (f * long)), ap = (1 - frac) / (1 + frac);
  let last = 0, x1 = 0, y1 = 0;
  for (let i = 0, p = 0; i < n; i++) {
    const x = line[p], l = x * (1 - damp) + last * damp;
    last = x;
    const y = ap * l + x1 - ap * y1;
    x1 = l; y1 = y;
    line[p] = y * keep;
    p = (p + 1) % len;
    out[i] = x * Math.min(1, i / 40) * Math.min(1, (n - i) / (rate * 0.3));
  }
  return [out];
}

function flute(rate: number, m: number, r: Dice) {
  const n = Math.floor(rate * 3.2), out = new Float32Array(n), f = hz(m), air = new Svf(rate);
  let p = 0;
  for (let i = 0; i < n; i++) {
    const t = i / rate, e = smooth(0, 0.11, t) * (1 - smooth(1.5, 3.1, t));
    const v = Math.sin(TAU * 4.7 * t) * 0.0045 * smooth(0.35, 1.0, t) - 0.018 * Math.exp(-t * 22);
    p += (TAU * f * (1 + v)) / rate;
    const breath = air.run(r() * 2 - 1, f * 2, 3).band;
    out[i] = e * (Math.sin(p) + 0.18 * Math.sin(2 * p) + 0.09 * Math.sin(3 * p) + breath * (0.30 + 0.7 * Math.exp(-t * 14)));
  }
  return [out];
}

/** Voices that say nothing: pulses through the shape of a mouth. For animals and for the babble of a crowd. */
interface Call { sec: number; f: (t: number) => number; e: (t: number) => number; mouth: [number, number, number][]; rough?: number; air?: number; growl?: number }
function call(rate: number, c: Call, r: Dice): Float32Array {
  const n = Math.floor(rate * c.sec), out = new Float32Array(n), res = c.mouth.map(() => new Svf(rate)), tilt = lowpass(rate, 3000);
  let p = 0, jit = 0;
  for (let i = 0; i < n; i++) {
    const t = i / n;
    jit += (r() * 2 - 1 - jit) * 0.004;
    p += (c.f(t) * (1 + jit * (c.rough ?? 0) * 12)) / rate;
    p -= Math.floor(p);
    // Opens slowly and shuts fast
    const pulse = p < 0.6 ? Math.sin((p / 0.6) * Math.PI) ** 2 - 0.3 : -0.3;
    const g = c.growl ? 0.55 + 0.45 * Math.sin((TAU * c.growl * i) / rate) : 1;
    const x = tilt((pulse + (r() * 2 - 1) * (c.air ?? 0.05)) * c.e(t) * g);
    let y = 0;
    for (let k = 0; k < res.length; k++) y += res[k].run(x, c.mouth[k][0], c.mouth[k][1]).band * c.mouth[k][2];
    out[i] = y;
  }
  return out;
}
const bow = (a: number, b: number) => (t: number) => smooth(0, a, t) * (1 - smooth(b, 1, t));
/** A line through points `[t, value]`. */
const line = (...p: [number, number][]) => (t: number) => {
  for (let i = 1; i < p.length; i++) if (t <= p[i][0]) return mix(p[i - 1][1], p[i][1], smooth(p[i - 1][0], p[i][0], t));
  return p[p.length - 1][1];
};

/** Whistled notes of a bird: `[start s, length s, from Hz, to Hz, level, trill Hz, trill depth]`. */
function song(rate: number, notes: number[][]): Float32Array {
  const end = Math.max(...notes.map((n) => n[0] + n[1])) + 0.05, out = new Float32Array(Math.ceil(end * rate));
  for (const [at, len, f0, f1, a, tr = 0, dep = 0] of notes) {
    let p = 0;
    const n = Math.floor(len * rate), o = Math.floor(at * rate);
    for (let i = 0; i < n; i++) {
      const t = i / n;
      p += (TAU * mix(f0, f1, t) * (1 + dep * Math.sin((TAU * tr * i) / rate))) / rate;
      out[o + i] += a * Math.sin(Math.PI * t) ** 1.6 * (Math.sin(p) + 0.12 * Math.sin(2 * p));
    }
  }
  return out;
}

const seq = (n: number, f: (i: number) => number[]) => Array.from({ length: n }, (_, i) => f(i));

/** Grains of noise: gravel, leaves, snow underfoot. */
function grains(rate: number, sec: number, count: number, f: [number, number], q: number, len: number, r: Dice, env: (t: number) => number): Float32Array {
  const out = new Float32Array(Math.floor(rate * sec));
  for (let g = 0; g < count; g++) {
    const at = r(), a = env(at) * (0.3 + 0.7 * r()), s = new Svf(rate), hzs = f[0] * (f[1] / f[0]) ** r(), o = Math.floor(at * out.length), n = Math.floor(len * rate * (0.5 + r()));
    for (let i = 0; i < n * 4 && o + i < out.length; i++) out[o + i] += s.run((r() * 2 - 1) * Math.exp(-i / n), hzs, q).band * a;
  }
  return out;
}

function step(rate: number, kind: string, r: Dice): Float32Array {
  const two = (t: number) => Math.exp(-(((t - 0.12) / 0.10) ** 2)) + 0.75 * Math.exp(-(((t - 0.52) / 0.16) ** 2));
  const v = 0.9 + 0.2 * r();
  switch (kind) {
    case 'grass': { const o = grains(rate, 0.30, 46, [900 * v, 5200], 1.1, 0.004, r, two); thump(rate, o, 130, 0.9, 0.022, r); return o; }
    case 'sand': { const o = grains(rate, 0.32, 120, [1400 * v, 6800], 0.8, 0.0022, r, (t) => bow(0.25, 0.4)(t)); thump(rate, o, 110, 0.7, 0.03, r); return o; }
    case 'snow': { const o = grains(rate, 0.34, 90, [420 * v, 1900], 5, 0.004, r, (t) => bow(0.3, 0.45)(t)); thump(rate, o, 100, 0.5, 0.03, r); return o; }
    case 'stone': { const o = grains(rate, 0.22, 16, [1500, 5200], 1.4, 0.003, r, two); thump(rate, o, 330 * v, 1.9, 0.012, r); for (let i = Math.floor(rate * 0.075), j = 0; i < o.length; i++, j++) o[i] += (r() * 2 - 1) * 0.11 * Math.exp(-j / (rate * 0.006)); return o; }
    case 'floor': { const o = strikes(rate, 0.26, [[182 * v, 0.6, 0.12], [410 * v, 0.35, 0.09], [980 * v, 0.14, 0.05]], 0.001, r); thump(rate, o, 700, 0.55, 0.007, r); return o; }
    case 'metal': { const o = strikes(rate, 0.5, [[142 * v, 0.7, 0.16], [517 * v, 0.20, 0.32], [1130 * v, 0.10, 0.28], [2210 * v, 0.05, 0.2]], 0.001, r); thump(rate, o, 600, 0.5, 0.007, r); return o; }
    case 'wade': { const o = grains(rate, 0.6, 60, [500, 3200], 1.6, 0.01, r, bow(0.2, 0.3)); addRound(o, gurgle(rate, Math.floor(rate * 0.5), [300, 1200], 3, 12, r).map((x, i, a) => x * Math.sin((Math.PI * i) / a.length)), 0, 0.8); return o; }
    default: { const o = new Float32Array(Math.floor(rate * 0.25)); thump(rate, o, 95 * v, 2, 0.035, r); return o; }
  }
}

/** Running water: bands of noise that swell and fade each on their own. No band is narrow enough to be heard as a note. */
function gurgle(rate: number, n: number, f: [number, number], bands: number, speed: number, r: Dice): Float32Array {
  const out = new Float32Array(n);
  for (let b = 0; b < bands; b++) {
    const s = noiseRing(n, r), mid = f[0] * (f[1] / f[0]) ** ((b + 0.5) / bands), knots = Math.round((n / rate) * speed * (0.7 + 0.6 * r()));
    const loud = wander(n, knots, r), shift = wander(n, knots, r), level = (f[0] / mid) ** 0.6;
    const part = ring(n, () => { const v = new Svf(rate); return (i) => v.run(s[i], mid * (0.8 + 0.4 * shift(i)), 1.3).band * (0.25 + loud(i) ** 2) * level; });
    for (let i = 0; i < n; i++) out[i] += part[i];
  }
  return out;
}

const stereo = (f: (side: number) => Float32Array) => [f(0), f(1)];
/** No clicks at either end. */
const ends = (rate: number, c: Float32Array) => { const a = rate * 0.0006, b = rate * 0.006, n = c.length; for (let i = 0; i < b; i++) { c[i] *= Math.min(1, i / a); c[n - 1 - i] *= i / b; } return c; };
const plus = (a: Float32Array, b: Float32Array, k = 1) => { for (let i = 0; i < a.length; i++) a[i] += b[i % b.length] * k; return a; };

/** What to make, in the order in which it is wanted. */
export function recipes(R: number): [string, () => { rate?: number; ch: Float32Array[]; }][] {
  const list: [string, () => { rate?: number; ch: Float32Array[] }][] = [];
  const loop = (name: string, sec: number, make: (n: number, r: Dice, side: number) => Float32Array, o: { rate?: number; mono?: boolean } = {}) => {
    const rate = o.rate ?? R, n = Math.floor(rate * sec), seed = [...name].reduce((a, c) => a * 31 + c.charCodeAt(0), 7) % 1e6;
    list.push([name, () => ({ rate, ch: toRms(o.mono ? [make(n, dice(seed), 0)] : stereo((s) => make(n, dice(seed + s * 977), s))) })]);
  };
  const shot = (name: string, make: (r: Dice) => Float32Array | Float32Array[], n = 1, peak = 0.8) => {
    for (let i = 0; i < n; i++) list.push([n > 1 ? name + i : name, () => { const o = make(dice([...name].reduce((a, c) => a * 33 + c.charCodeAt(0), 5) % 99991 + i * 101)); return { ch: toPeak((Array.isArray(o) ? o : [o]).map((c) => ends(R, c)), peak) }; }]);
  };
  const L = 16000;

  // ---- First what is heard at once
  shot('tick', (r) => { const o = strikes(R, 0.09, [[1250, 0.7, 0.035], [2480, 0.25, 0.02]], 0.0012, r); return o; }, 1, 0.5);
  shot('open', (r) => { const a = strikes(R, 0.5, [[hz(79), 0.5, 0.3], [hz(91), 0.12, 0.15]], 0.004, r); addRound(a, strikes(R, 0.4, [[hz(84), 0.45, 0.3], [hz(96), 0.1, 0.15]], 0.004, r), Math.floor(R * 0.06), 1); return a; }, 1, 0.5);
  loop('wind', 14, (n, r) => {
    const s = noiseRing(n, r, 'pink'), f = wander(n, 9, r), a = wander(n, 7, r);
    return ring(n, () => { const v = new Svf(L), w = new Svf(L); return (i) => { const k = a(i); return (v.run(s[i], 170 + 420 * f(i), 1.1).band + 0.35 * w.run(s[(i + 991) % n], 700 + 900 * f(i + n / 2), 2.4).band * k) * (0.35 + 0.65 * k); }; });
  }, { rate: L });
  loop('leaves', 9, (n, r) => {
    const s = noiseRing(n, r), a = wander(n, 8, r), b = wander(n, 160, r);
    return ring(n, () => { const v = new Svf(R), h = highpass(R, 900); return (i) => h(v.run(s[i], 2600 + 1500 * a(i), 0.7).band) * (0.15 + 0.85 * a(i)) * (0.35 + 0.65 * b(i) ** 2); });
  });
  for (const k of ['stone', 'grass', 'floor', 'sand', 'snow', 'metal', 'wade', 'dull']) shot('step_' + k, (r) => step(R, k, r), 4);

  // ---- Music
  shotNotes('piano', (m, r) => piano(R, m, r));
  for (const [k, cents, amps] of [
    ['warm', 26, (h: number, f: number) => h ** -1.55 / (1 + (f / 1500) ** 3)],
    ['choir', 38, (h: number, f: number) => h ** -0.7 * (Math.exp(-(((f - 480) / 260) ** 2)) + 0.45 * Math.exp(-(((f - 920) / 240) ** 2)) + 0.07 * Math.exp(-(((f - 2700) / 420) ** 2)) + 0.05 / h)],
    ['glass', 7, (h: number) => ([1, 0.05, 0.22, 0.10, 0.06, 0, 0.05, 0.03][h - 1] ?? 0)],
  ] as [keyof typeof ROOTS, number, (h: number, f: number) => number][]) {
    for (const m of ROOTS[k]) list.push([k + m, () => ({ ch: toRms(ensemble(R, 1 << 17, hz(m), cents, amps, dice(m * 7 + cents)), 0.12) })]);
  }
  shotNotes('harp', (m, r) => pluck(R, m, 0.45, clamp(5 - (m - 43) * 0.06, 1.6, 5), 0.42, r));
  shotNotes('keys', (m, r) => keys(R, m, r));
  shotNotes('koto', (m, r) => pluck(R, m, 0.93, clamp(4.2 - (m - 48) * 0.05, 1.5, 4.2), 0.11, r));
  shotNotes('bell', (m, r) => [strikes(R, 4, [[hz(m), 0.8, 3.6], [hz(m) * 2.756, 0.28, 1.5], [hz(m) * 5.404, 0.12, 0.6], [hz(m) * 1.002, 0.3, 3.2]], 0.002, r)]);
  shotNotes('mallet', (m, r) => { const f = hz(m), o = strikes(R, 1.8, [[f, 1, clamp(2.1 - (m - 48) * 0.03, 0.7, 2.1)], [f * 3.98, 0.20, 0.35], [f * 9.1, 0.07, 0.12]], 0.002, r); thump(R, o, 700, 0.3, 0.007, r); return [o]; });
  shotNotes('flute', (m, r) => flute(R, m, r));
  function shotNotes(name: keyof typeof ROOTS, make: (m: number, r: Dice) => Float32Array[]) {
    for (const m of ROOTS[name]) list.push([name + m, () => ({ ch: toPeak(make(m, dice(m * 13 + name.length))) })]);
  }
  shot('kick', () => { const n = Math.floor(R * 0.4), o = new Float32Array(n); let p = 0; for (let i = 0; i < n; i++) { const t = i / R; p += (TAU * (46 + 62 * Math.exp(-t * 34))) / R; o[i] = Math.sin(p) * Math.exp(-t * 11) * Math.min(1, i / 60); } return o; });
  shot('brush', (r) => { const o = new Float32Array(Math.floor(R * 0.34)), h = highpass(R, 1700), l = lowpass(R, 6500); for (let i = 0; i < o.length; i++) { const t = i / R; o[i] = l(h(r() * 2 - 1)) * (0.8 * Math.exp(-t * 26) + 0.35 * smooth(0, 0.06, t) * Math.exp(-t * 14)); } return o; }, 2);
  shot('shaker', (r) => { const o = new Float32Array(Math.floor(R * 0.12)), h = highpass(R, 5200); for (let i = 0; i < o.length; i++) { const t = i / R; o[i] = h(r() * 2 - 1) * smooth(0, 0.02, t) * Math.exp(-t * 42); } return o; }, 2);
  shot('rim', (r) => strikes(R, 0.2, [[820, 0.6, 0.07], [1730, 0.35, 0.05], [2900, 0.1, 0.03]], 0.0008, r));
  // The room everything rings in
  const hall = (sec: number, bright: number) => () => ({ ch: stereo((s) => {
    const r = dice(4001 + s), n = Math.floor(R * sec), o = new Float32Array(n), v = new Svf(R), h = highpass(R, 140);
    for (let i = 0; i < n; i++) { const t = i / n; o[i] = h(v.run((r() * 2 - 1) * smooth(0, 0.012, t) * Math.exp(-6.2 * t), mix(bright, 700, Math.sqrt(t)), 0.6).lo); }
    let e = 0; for (const x of o) e += x * x;
    return o.map((x) => x / Math.sqrt(e));
  }) });
  list.push(['hall', hall(R > 30000 ? 3.4 : 2, 6500)]);

  // ---- Weather and water
  const rainOf = (f: [number, number], many: number, soft: number, hiss: number) => (n: number, r: Dice) => {
    const s = noiseRing(n, r), o = ring(n, () => { const v = new Svf(R), h = highpass(R, f[0]); return (i) => h(v.run(s[i], hiss, 0.6).lo) * soft; });
    return plus(o, grains(R, n / R, Math.floor((many * n) / R), f, 0.8, 0.0016, r, () => 0.5), 1);
  };
  loop('rain', 7, rainOf([1700, 7000], 260, 0.16, 5200));
  loop('roof', 7, rainOf([260, 1500], 90, 0.10, 1300));
  shot('thunder', (r) => {
    const n = Math.floor(R * 7), a = new Float32Array(n), p = pink(r), v = new Svf(R), v2 = new Svf(R), hits = Array.from({ length: 11 }, () => [r() ** 1.6 * 3.2, 0.25 + r()]);
    for (let i = 0; i < n; i++) { const t = i / R; let e = 0; for (const [at, k] of hits) if (t > at) e += k * Math.exp(-(t - at) * 2.6) * Math.min(1, (t - at) * 40); a[i] = v2.run(v.run(p(), mix(900, 90, smooth(0, 2.8, t)), 0.7).lo, 70, 1.2).lo * 1.2 * e * (1 - smooth(5, 7, t)) + v.lo * 0.5 * e * (1 - smooth(5, 7, t)); }
    return a;
  }, 2);
  loop('surf', 21, (n, r, side) => {
    const out = new Float32Array(n), s = noiseRing(n, r, 'pink'), times = [0.02, 0.35, 0.655], w = dice(5);
    for (const at of times) {
      const big = 0.7 + 0.5 * w(), late = w() * 0.03 * side, v = new Svf(R), h = highpass(R, 1500), len = Math.floor(R * 9.5), o = Math.floor((at + late) * n);
      for (let i = 0; i < len; i++) {
        const t = i / R, x = s[(o + i) % n];
        const swell = smooth(0, 2.5, t) * Math.exp(-Math.max(0, t - 2.7) * 0.9), wash = smooth(2.3, 3.0, t) * Math.exp(-Math.max(0, t - 3.1) * 0.55);
        const fizz = h(x) * wash * (0.55 + 0.45 * Math.sin(t * 5.1 + side)) * 0.6;
        out[(o + i) % n] += (v.run(x, 160 + 1900 * smooth(1.6, 3.0, t) * Math.exp(-Math.max(0, t - 3) * 0.5), 0.8).lo * (swell + 0.8 * wash) + fizz) * big * (1 - smooth(8, 9.5, t));
      }
    }
    return plus(out, ring(n, () => { const l = lowpass(R, 300); return (i) => l(s[i]); }), 0.22);
  });
  loop('stream', 7, (n, r) => {
    return gurgle(R, n, [260, 1500], 6, 7, r);
  });
  loop('falls', 7, (n, r) => {
    const s = noiseRing(n, r, 'pink'), a = wander(n, 60, r);
    return ring(n, () => { const v = new Svf(R), l = lowpass(R, 95), h = highpass(R, 2600); return (i) => v.run(s[i], 560 + 160 * a(i), 0.5).lo * 0.8 + l(s[(i + 77) % n]) * 2.6 + h(s[i]) * 0.05 * (0.6 + 0.4 * a(i)); });
  });
  loop('deep', 13, (n, r) => {
    const s = noiseRing(n, r, 'pink'), a = wander(n, 6, r), f = wander(n, 5, r);
    const o = ring(n, () => { const v = new Svf(L), l = lowpass(L, 70); return (i) => v.run(s[i], 110 + 150 * f(i), 2.2).lo * (0.5 + 0.5 * a(i)) + l(s[(i + 313) % n]) * 1.6; });
    return o;
  }, { rate: L });
  shot('splash', (r) => { const n = Math.floor(R * 1.8), o = new Float32Array(n), v = new Svf(R); for (let i = 0; i < n; i++) { const t = i / R; o[i] = v.run(r() * 2 - 1, 400 + 3600 * Math.exp(-t * 3.4), 0.6).lo * smooth(0, 0.02, t) * (Math.exp(-t * 6) + 0.25 * Math.exp(-t * 2.2)); } addRound(o, gurgle(R, Math.floor(R * 1.2), [300, 1400], 4, 12, r).map((x, i, a) => x * Math.sin((Math.PI * i) / a.length)), Math.floor(R * 0.2), 0.12); return o; });

  // ---- Towns
  loop('city', 15, (n, r) => {
    const s = noiseRing(n, r, 'pink'), a = wander(n, 8, r), b = wander(n, 13, r);
    return ring(n, () => { const l = lowpass(L, 130), v = new Svf(L), w = new Svf(L); return (i) => l(s[i]) * 1.5 + v.run(s[(i + 555) % n], 360 + 260 * b(i), 1).band * (0.10 + 0.55 * a(i) ** 2) + w.run(s[(i + 99) % n], 1300, 0.8).band * 0.10 * b(i); });
  }, { rate: L });
  loop('crowd', 11, (n, r) => {
    const out = new Float32Array(n), vowels = [[300, 870], [390, 1990], [530, 1840], [570, 840], [660, 1720], [730, 1090], [440, 1020]];
    for (let who = 0; who < 9; who++) {
      const high = r() < 0.5 ? 118 : 205, near = 0.35 + 0.65 * r();
      for (let t = r() * 2; t < n / L; ) {
        const words = 2 + Math.floor(r() * 6);
        for (let k = 0; k < words; k++) {
          const v = vowels[Math.floor(r() * 7)], sec = 0.09 + 0.13 * r(), f0 = high * (0.9 + 0.3 * r()) * (1 - (0.12 * k) / words);
          addRound(out, call(L, { sec, f: (x) => f0 * (1 + 0.05 * Math.sin(x * 3)), e: bow(0.25, 0.6), mouth: [[v[0], 5, 1], [v[1], 7, 0.45], [2600, 6, 0.10]], air: 0.12 }, r), Math.floor(t * L) % n, near);
          t += sec * (0.95 + 0.4 * r());
        }
        t += 0.4 + 2.2 * r();
      }
    }
    return out;
  }, { rate: L });
  loop('tyres', 5, (n, r) => { const s = noiseRing(n, r, 'pink'); return ring(n, () => { const v = new Svf(R), l = lowpass(R, 160); return (i) => v.run(s[i], 820, 0.7).band + l(s[(i + 55) % n]) * 0.9; }); }, { mono: true });
  loop('rails', 6, (n, r) => { const s = noiseRing(n, r, 'pink'), a = wander(n, 40, r); return ring(n, () => { const v = new Svf(R), l = lowpass(R, 105), w = new Svf(R); return (i) => l(s[i]) * 2.4 + v.run(s[(i + 9) % n], 420, 1.4).band * 0.8 + w.run(s[i], 2300, 9).band * 0.10 * a(i); }); }, { mono: true });
  shot('clack', (r) => { const o = new Float32Array(Math.floor(R * 0.7)); for (const [at, k] of [[0, 1], [0.17, 0.8]]) { const h = strikes(R, 0.3, [[96, 1, 0.16], [212, 0.5, 0.12], [640, 0.16, 0.06], [1480, 0.05, 0.05]], 0.0015, r); addRound(o, h, Math.floor(at * R), k); } return o; });
  shot('gong', (r) => strikes(R, 0.9, [[712, 0.8, 0.75], [1427, 0.35, 0.5], [2190, 0.22, 0.3], [2960, 0.12, 0.2]], 0.001, r));
  shot('chime', (r) => { const o = new Float32Array(Math.floor(R * 2.4)); for (const [m, at] of [[76, 0], [72, 0.52]]) addRound(o, strikes(R, 1.8, [[hz(m), 0.8, 1.6], [hz(m) * 2, 0.22, 0.9], [hz(m) * 3, 0.10, 0.5]], 0.004, r), Math.floor(at * R), 1); return o; });
  shot('slide', (r) => { const n = Math.floor(R * 0.75), o = new Float32Array(n), v = new Svf(R); for (let i = 0; i < n; i++) { const t = i / n; o[i] = v.run(r() * 2 - 1, 500 + 900 * Math.sin(Math.PI * t), 1.2).band * Math.sin(Math.PI * t) ** 1.4 * 0.5; } thump(R, o, 260, 0.3, 0.012, r); addRound(o, strikes(R, 0.15, [[150, 0.25, 0.08]], 0.002, r), Math.floor(R * 0.58), 1); return o; });
  shot('thud', (r) => { const o = strikes(R, 0.45, [[88, 1, 0.2], [176, 0.4, 0.12], [430, 0.12, 0.06]], 0.0015, r); thump(R, o, 900, 0.7, 0.009, r); return o; });
  shot('hiss', (r) => { const n = Math.floor(R * 1.1), o = new Float32Array(n), v = new Svf(R); for (let i = 0; i < n; i++) { const t = i / R; o[i] = v.run(r() * 2 - 1, 3800 - 1800 * t, 0.8).band * smooth(0, 0.03, t) * Math.exp(-t * 4); } addRound(o, strikes(R, 0.25, [[120, 0.4, 0.12], [340, 0.15, 0.07]], 0.002, r), 0, 1); return o; });
  shot('clink', (r) => { const f = 1900 + 1500 * r(); return strikes(R, 0.5, [[f, 0.6, 0.3], [f * 1.51, 0.3, 0.2], [f * 2.63, 0.16, 0.12]], 0.0006, r); }, 3);
  loop('typing', 6, (n, r) => { const o = new Float32Array(n); for (let t = 0; t < n / R; t += r() < 0.15 ? 0.5 * r() : 0.07 + 0.12 * r()) addRound(o, strikes(R, 0.05, [[1700 + 900 * r(), 0.4, 0.012], [420 + 120 * r(), 0.5, 0.02]], 0.0006, r), Math.floor(t * R) % n, 0.3 + 0.7 * r()); return o; });
  loop('machine', 4, (n, r) => { const s = noiseRing(n, r, 'pink'), o = ring(n, () => { const v = new Svf(L), l = lowpass(L, 200); return (i) => { const b = (i / n) * 8 % 1; return l(s[i]) + v.run(s[i], 520, 1.6).band * 0.8 * Math.exp(-b * 7) + 0.10 * Math.sin((TAU * 100 * i) / L) + 0.05 * Math.sin((TAU * 200 * i) / L); }; }); for (let k = 0; k < 4; k++) addRound(o, strikes(L, 0.25, [[92, 0.5, 0.12], [330, 0.2, 0.08]], 0.002, r), Math.floor((k * n) / 4), 0.7); return o; }, { rate: L });
  loop('arcade', 8, (n, r) => { const o = new Float32Array(n), sc = [0, 2, 4, 7, 9, 12, 14, 16]; for (let v = 0; v < 4; v++) for (let t = 0; t < 64; t++) if (r() < 0.42) { const m = 60 + v * 7 + sc[Math.floor(r() * 8)], w = (TAU * hz(m)) / R, len = Math.floor(R * 0.09), at = Math.floor((t * n) / 64); for (let i = 0; i < len; i++) o[(at + i) % n] += Math.tanh(3 * Math.sin(w * i)) * 0.25 * (1 - i / len); } return ring(n, () => { const l = lowpass(R, 1900); return (i) => l(o[i]); }); });

  // ---- Vehicles
  loop('engine', 1.6, (n, r) => {
    // 1500 rpm: eight turns of the camshaft in 0.64 s, times two and a half
    const amp = Array.from({ length: 48 }, (_, k) => { const o = k + 1; return (o % 4 === 0 ? 1 : o % 2 === 0 ? 0.42 : 0.13) * (0.7 + 0.6 * r()) / (1 + (o / 9) ** 1.35); }), ph = amp.map(() => r() * TAU), s = noiseRing(n, r, 'pink');
    return ring(n, () => { const v = new Svf(R); return (i) => { const p = (TAU * 12.5 * i) / R; let y = 0; for (let k = 0; k < 48; k++) y += amp[k] * Math.sin(p * (k + 1) + ph[k]); return y + v.run(s[i], 500, 0.7).band * (0.5 + 0.5 * Math.sin(p * 4)) * 1.4; }; });
  }, { mono: true });
  loop('jet', 7, (n, r) => { const s = noiseRing(n, r, 'pink'), a = wander(n, 90, r); return ring(n, () => { const l = lowpass(R, 120), v = new Svf(R); return (i) => l(s[i]) * 2.2 * (0.7 + 0.3 * a(i)) + v.run(s[(i + 31) % n], 620, 0.55).lo * 0.8; }); });
  loop('whine', 4, (n) => ring(n, () => (i) => { const t = i / R, w = 1 + 0.0009 * Math.sin(TAU * 0.5 * t); return Math.sin(TAU * 1180 * t * 1 + w) + 0.5 * Math.sin(TAU * 1770 * t + 2 * Math.sin(TAU * 0.75 * t)) + 0.3 * Math.sin(TAU * 2360 * t); }), { mono: true });
  loop('diesel', 2, (n, r) => { const s = noiseRing(n, r, 'pink'), o = new Float32Array(n); for (let k = 0; k < 14; k++) addRound(o, strikes(L, 0.3, [[47, 1, 0.22], [94, 0.6, 0.16], [141 + 9 * r(), 0.3, 0.1], [370, 0.07, 0.06]], 0.006, r), Math.floor((k * n) / 14), 0.8 + 0.3 * r()); return plus(o, ring(n, () => { const l = lowpass(L, 180); return (i) => l(s[i]); }), 0.5); }, { rate: L, mono: true });
  loop('motor', 4, (n, r) => { const s = noiseRing(n, r, 'pink'); return ring(n, () => { const l = lowpass(L, 160); return (i) => { const t = i / L; return 0.6 * Math.sin(TAU * 55 * t) + 0.5 * Math.sin(TAU * 110 * t + 0.5 * Math.sin(TAU * 0.5 * t)) + 0.2 * Math.sin(TAU * 165 * t) + 0.10 * Math.sin(TAU * 440 * t) * (0.6 + 0.4 * Math.sin(TAU * 1.25 * t)) + l(s[i]) * 0.9; }; }); }, { rate: L, mono: true });
  list.push(['drive', () => ({ ch: toRms(ensemble(R, 1 << 16, 55, 16, (k, f) => [1, 0.8, 0.5, 0.42, 0.2, 0.22, 0.08, 0.2, 0.05, 0.08, 0, 0.09, 0, 0, 0, 0.07][k - 1] / (1 + (f / 900) ** 2) || 0, dice(55))) })]);
  loop('wash', 6, (n, r) => { const s = noiseRing(n, r), a = wander(n, 12, r); return plus(ring(n, () => { const v = new Svf(R); return (i) => v.run(s[i], 500 + 700 * a(i), 0.6).lo * (0.5 + 0.5 * a(i)); }), gurgle(R, n, [250, 1100], 4, 5, r), 0.6); });
  loop('screech', 3, (n, r) => { const a = wander(n, 60, r), b = wander(n, 47, r), s = noiseRing(n, r); return ring(n, () => { const v = new Svf(R), w = new Svf(R), u = new Svf(R); return (i) => v.run(s[i], 860 + 90 * a(i), 26).band * (0.4 + a(i)) + 0.7 * w.run(s[i], 1240 + 120 * b(i), 30).band * b(i) + 0.35 * u.run(s[i], 600, 0.8).band; }); }, { mono: true });
  shot('servo', (r) => { const n = Math.floor(R * 1.5), o = new Float32Array(n), v = new Svf(R); let p = 0; for (let i = 0; i < n; i++) { const t = i / n, f = line([0, 90], [0.35, 330], [0.6, 260], [1, 520])(t); p += (TAU * f) / R; o[i] = (0.30 * Math.sin(p + 1.4 * Math.sin(p * 2.01)) + v.run(r() * 2 - 1, f * 5, 2.5).band * 0.55) * Math.sin(Math.PI * t) ** 0.6; } for (const [at, k] of [[0.02, 0.8], [0.55, 0.5], [0.9, 1]]) addRound(o, strikes(R, 0.35, [[74, 0.9, 0.16], [231, 0.4, 0.14], [890, 0.09, 0.1]], 0.001, r), Math.floor(at * n * 0.98), k); return o.map((x, i) => x * Math.min(1, (n - i) / (R * 0.12))); });
  shot('sonar', (r) => { const o = strikes(R, 4.5, [[1046, 0.7, 3.2], [1049, 0.3, 3.8], [2093, 0.05, 1]], 0.012, r); addRound(o, strikes(R, 3, [[1040, 0.2, 2.6]], 0.06, r).subarray(0, Math.floor(R * 2.9)), Math.floor(R * 1.3), 1); return o; });
  shot('horn', (r) => { const n = Math.floor(R * 3.6), o = new Float32Array(n), l = lowpass(R, 900); for (let i = 0; i < n; i++) { const t = i / R; let y = 0; for (const f of [87, 130.8]) for (let k = 1; k < 9; k++) y += Math.sin(TAU * f * k * t + k * k) / k ** 1.1; o[i] = l(y + (r() - 0.5) * 0.5) * smooth(0, 0.22, t) * (1 - smooth(2.7, 3.6, t)); } return o; });

  // ---- Living things. Whistles first
  shot('bird_a', (r) => { const f = 3300 + 700 * r(), n = 3 + Math.floor(r() * 3); return song(R, seq(n * 2, (i) => [i * 0.17, 0.11, i % 2 ? f * 0.76 : f * 1.04, i % 2 ? f * 0.74 : f, i % 2 ? 0.8 : 1])); }, 2, 0.6);
  shot('bird_b', (r) => { const f = 4200 + 900 * r(); return song(R, seq(4 + Math.floor(r() * 5), (i) => [i * 0.15 + 0.03 * r(), 0.10 + 0.05 * r(), f * (0.95 + 0.2 * r()), f * (0.8 + 0.2 * r()), 0.4 + 0.5 * r(), 28, 0.03])); }, 3, 0.6);
  shot('bird_c', (r) => { const f = 2300 + 300 * r(); return song(R, [[0, 0.28, f, f * 1.02, 0.8], [0.34, 0.16, f * 1.34, f * 1.2, 1], [0.54, 0.34, f * 1.05, f * 0.88, 0.8, 22, 0.05], [0.98, 0.09, f * 1.7, f * 1.5, 0.6], [1.10, 0.09, f * 1.6, f * 1.9, 0.6]]); }, 2, 0.6);
  // The bush warbler among bamboo and blossom
  shot('warbler', () => song(R, [[0, 0.95, 1510, 1530, 0.75], [1.04, 0.09, 1900, 3300, 1], [1.15, 0.13, 3500, 2100, 1], [1.30, 0.20, 2500, 1800, 0.8]]), 1, 0.6);
  shot('cuckoo', () => song(R, [[0, 0.20, 700, 690, 1], [0.32, 0.30, 560, 545, 0.9]]), 1, 0.6);
  shot('owl', (r) => song(R, [[0, 0.32, 390, 380, 0.9, 5, 0.01], [0.62, 0.16, 395, 385, 0.6], [0.84, 0.62, 400, 365, 1, 6, 0.012 + 0.004 * r()]]), 1, 0.6);
  shot('jungle', (r) => { const f = 900 + 500 * r(); return song(R, seq(5, (i) => [i * 0.24, 0.18, f * (1 + 0.09 * i), f * (1.7 + 0.12 * i), 0.5 + 0.1 * i])); }, 2, 0.6);
  shot('gull', (r) => { const parts = new Float32Array(Math.floor(R * 1.7)), n = 2 + Math.floor(r() * 3); for (let i = 0; i < n; i++) addRound(parts, call(R, { sec: 0.32, f: line([0, 700], [0.25, 1150], [1, 780]), e: bow(0.15, 0.5), mouth: [[1500, 3, 1], [2700, 4, 0.8], [4300, 5, 0.3]], air: 0.12, rough: 0.6 }, r), Math.floor(i * 0.36 * R), 1 - i * 0.14); return parts; }, 3, 0.6);
  shot('eagle', (r) => call(R, { sec: 0.95, f: line([0, 1900], [0.12, 2700], [1, 2050]), e: bow(0.08, 0.35), mouth: [[2600, 3, 1], [4600, 4, 0.5]], air: 0.35, rough: 0.8 }, r), 1, 0.6);
  shot('crow', (r) => { const o = new Float32Array(Math.floor(R * 1.3)); for (let i = 0; i < 2; i++) addRound(o, call(R, { sec: 0.42, f: line([0, 470], [0.2, 560], [1, 430]), e: bow(0.12, 0.5), mouth: [[1150, 4, 1], [1900, 5, 0.7], [3200, 6, 0.3]], air: 0.45, rough: 1.6, growl: 62 }, r), Math.floor(i * 0.62 * R), 1); return o; }, 1, 0.6);
  loop('crickets', 7, (n, r) => {
    const o = new Float32Array(n);
    for (let who = 0; who < 6; who++) {
      const f = 3700 + 1300 * r(), every = n / Math.round((n / R) / (0.42 + 0.5 * r())), near = 0.15 + 0.85 * r() ** 2, len = Math.floor(R * 0.017), off = r() * every;
      for (let t = off; t < n + off - 1; t += every) for (let k = 0; k < 3; k++) for (let i = 0; i < len; i++) o[(Math.floor(t) + Math.floor(k * R * 0.028) + i) % n] += Math.sin((TAU * f * i) / R) * Math.sin((Math.PI * i) / len) * near;
    }
    return o;
  });
  loop('cicada', 10, (n, r) => { const s = noiseRing(n, r), a = wander(n, 5, r); return ring(n, () => { const v = new Svf(R), w = new Svf(R); return (i) => w.run(v.run(s[i], 4700, 7).band, 5200, 4).band * (0.55 + 0.45 * Math.sin((TAU * 90 * i) / R)) * (0.2 + 0.8 * a(i)); }); });
  loop('frogs', 9, (n, r) => { const o = new Float32Array(n); for (let who = 0; who < 5; who++) { const f = 280 + 420 * r(), near = 0.3 + 0.7 * r(); for (let t = r(); t < n / R; t += 0.55 + 1.6 * r()) addRound(o, call(R, { sec: 0.16 + 0.12 * r(), f: () => 78 + f * 0.08, e: bow(0.3, 0.6), mouth: [[f * 1.6, 7, 1], [f * 4.4, 9, 0.7]], air: 0.05, growl: 34 }, r), Math.floor(t * R) % n, near); } return o; });
  shot('elephant', (r) => call(R, { sec: 1.6, f: line([0, 260], [0.2, 470], [0.7, 520], [1, 300]), e: bow(0.12, 0.6), mouth: [[680, 3, 1], [1300, 4, 1], [2500, 5, 0.5]], air: 0.3, rough: 1.2, growl: 38 }, r));
  shot('roar', (r) => call(R, { sec: 2.3, f: line([0, 62], [0.25, 98], [1, 48]), e: bow(0.2, 0.4), mouth: [[260, 2, 1], [560, 3, 0.8], [1100, 3, 0.25]], air: 0.55, rough: 2.2, growl: 21 }, r));
  shot('howl', (r) => call(R, { sec: 3.4, f: line([0, 290], [0.18, 520], [0.65, 545], [1, 330]), e: bow(0.15, 0.55), mouth: [[540, 5, 1], [1080, 5, 0.25]], air: 0.04, rough: 0.12 }, r));
  shot('neigh', (r) => call(R, { sec: 1.5, f: (t) => mix(900, 420, t) * (1 + 0.16 * Math.sin(TAU * 8.5 * t * 1.5)), e: bow(0.06, 0.35), mouth: [[1000, 3, 1], [1900, 4, 0.7], [3000, 5, 0.3]], air: 0.2, rough: 0.7 }, r));
  shot('low', (r) => call(R, { sec: 1.7, f: line([0, 105], [0.3, 150], [1, 118]), e: bow(0.18, 0.7), mouth: [[330, 4, 1], [780, 5, 0.5], [2100, 6, 0.08]], air: 0.10, rough: 0.5 }, r));
  shot('bleat', (r) => call(R, { sec: 0.8, f: (t) => 330 * (1 + 0.05 * Math.sin(TAU * 9 * t * 0.8)), e: (t) => bow(0.1, 0.6)(t) * (0.6 + 0.4 * Math.sin(TAU * 9 * t * 0.8)), mouth: [[760, 5, 1], [1700, 6, 0.6], [2700, 6, 0.3]], air: 0.12, rough: 0.5 }, r));
  shot('bark', (r) => { const o = new Float32Array(Math.floor(R * 1.5)); for (let i = 0; i < 4; i++) addRound(o, call(R, { sec: 0.2, f: line([0, 270], [0.3, 380], [1, 240]), e: bow(0.12, 0.4), mouth: [[620, 3, 1], [1350, 4, 0.7]], air: 0.35, rough: 1.8 }, r), Math.floor(i * 0.33 * R), 0.7 + 0.3 * r()); return o; });
  shot('honk', (r) => { const o = new Float32Array(Math.floor(R * 1.4)); for (let i = 0; i < 5; i++) addRound(o, call(R, { sec: 0.15, f: line([0, 390], [1, 430]), e: bow(0.15, 0.6), mouth: [[950, 5, 1], [2100, 6, 0.6]], air: 0.12, rough: 0.8 }, r), Math.floor((i * 0.22 + 0.05 * r()) * R), 0.5 + 0.5 * r()); return o; });
  shot('squawk', (r) => call(R, { sec: 0.45, f: line([0, 820], [0.3, 1250], [1, 700]), e: bow(0.08, 0.5), mouth: [[1600, 3, 1], [3100, 4, 0.8]], air: 0.35, rough: 2, growl: 74 }, r), 2);
  shot('hoot', (r) => { const o = new Float32Array(Math.floor(R * 1.9)); for (let i = 0; i < 6; i++) addRound(o, call(R, { sec: 0.2, f: line([0, 300 + i * 40], [1, 520 + i * 60]), e: bow(0.25, 0.6), mouth: [[620 + i * 50, 4, 1], [1200, 5, 0.3]], air: 0.15, rough: 0.4 }, r), Math.floor(i * 0.27 * R), 0.4 + 0.12 * i); return o; });
  shot('grunt', (r) => { const o = new Float32Array(Math.floor(R * 1.6)); for (let i = 0; i < 3; i++) addRound(o, call(R, { sec: 0.34, f: line([0, 74], [1, 58]), e: bow(0.15, 0.5), mouth: [[210, 3, 1], [470, 4, 0.5]], air: 0.3, rough: 2, growl: 24 }, r), Math.floor(i * 0.46 * R), 1 - i * 0.2); return o; });
  shot('dolphin', (r) => { const o = song(R, [[0, 0.5, 5200, 9000, 0.6, 7, 0.10], [0.6, 0.4, 8500, 6000, 0.5, 9, 0.06], [1.1, 0.35, 5600, 8800, 0.5]]); for (let k = 0, t = 0, d = 0.05; k < 26; k++, t += d, d *= 0.94) addRound(o, strikes(R, 0.01, [[5200 + 900 * r(), 0.5, 0.004]], 0.0003, r), Math.floor(t * R), 0.8); return o; });
  shot('whale', (r) => {
    const parts = [[0, 2.6, 190, 420, 310], [3.0, 1.9, 340, 150, 120], [5.3, 2.8, 230, 260, 560]], o = new Float32Array(Math.floor(R * 8.4));
    for (const [at, sec, a, b, c] of parts) addRound(o, call(R, { sec, f: (t) => line([0, a], [0.5, b], [1, c])(t) * (1 + 0.012 * Math.sin(TAU * 5 * t * sec)), e: bow(0.25, 0.65), mouth: [[340, 3, 1], [800, 4, 0.4], [1500, 5, 0.12]], air: 0.03, rough: 0.12 }, r), Math.floor(at * R), 1);
    return o;
  }, 2);
  shot('codas', (r) => { const o = new Float32Array(Math.floor(R * 2.6)); for (const t of [0, 0.3, 0.6, 0.78, 0.96, 1.6, 1.9]) addRound(o, strikes(R, 0.05, [[2400 + 300 * r(), 0.8, 0.012], [900, 0.4, 0.02]], 0.0004, r), Math.floor(t * R), 0.8 + 0.2 * r()); return o; });
  return list;
}
