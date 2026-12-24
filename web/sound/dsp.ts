// Small building blocks for making sounds out of nothing. Runs in the worker (and in Node, for tests).

export type Dice = () => number;

export const TAU = Math.PI * 2;
export const dice = (seed: number): Dice => {
  let a = (seed * 2654435761) | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};
export const hz = (midi: number) => 440 * 2 ** ((midi - 69) / 12);
export const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const smooth = (a: number, b: number, x: number) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** State-variable filter whose cutoff may change with every sample. */
export class Svf {
  lo = 0; band = 0; hi = 0;
  private readonly rate: number;
  constructor(rate: number) { this.rate = rate; }
  run(x: number, f: number, q: number) {
    const g = Math.tan(Math.PI * Math.min(f / this.rate, 0.45)), k = 1 / q;
    const hi = (x - (k + g) * this.s1 - this.s2) / (1 + g * (g + k));
    const band = g * hi + this.s1;
    const lo = g * band + this.s2;
    this.s1 = g * hi + band;
    this.s2 = g * band + lo;
    this.hi = hi; this.band = band * k; this.lo = lo;
    return this;
  }
  private s1 = 0;
  private s2 = 0;
}

export const lowpass = (rate: number, f: number) => { let y = 0; const k = 1 - Math.exp((-TAU * f) / rate); return (x: number) => (y += k * (x - y)); };
export const highpass = (rate: number, f: number) => { const l = lowpass(rate, f); return (x: number) => x - l(x); };

/** Pink noise, after Paul Kellet. */
export const pink = (r: Dice) => {
  let a = 0, b = 0, c = 0;
  return () => {
    const w = r() * 2 - 1;
    a = 0.99765 * a + w * 0.099046;
    b = 0.963 * b + w * 0.2965164;
    c = 0.57 * c + w * 1.0526913;
    return (a + b + c + w * 0.1848) * 0.25;
  };
};

/** A seamless loop: the same input goes round twice, and the second time the filters are in full swing. */
export function ring(n: number, make: () => (i: number) => number): Float32Array {
  const out = new Float32Array(n), f = make();
  for (let i = 0; i < n; i++) f(i);
  for (let i = 0; i < n; i++) out[i] = f(i);
  return out;
}
/** Noise that comes back to where it began. */
export function noiseRing(n: number, r: Dice, colour: 'white' | 'pink' = 'white'): Float32Array {
  const white = new Float32Array(n);
  for (let i = 0; i < n; i++) white[i] = r();
  if (colour === 'white') return white.map((v) => v * 2 - 1);
  return ring(n, () => { let k = 0; return pink(() => white[k++ % n]); });
}
/** Slow wandering between 0 and 1 that closes after `n` samples, with `knots` turns. */
export function wander(n: number, knots: number, r: Dice): (i: number) => number {
  const p = Array.from({ length: knots }, () => r());
  return (i) => {
    const x = ((i % n) / n) * knots, k = Math.floor(x), t = x - k, s = t * t * (3 - 2 * t);
    return mix(p[k % knots], p[(k + 1) % knots], s);
  };
}
/** Add `src` at sample `at`, going round the end. */
export function addRound(dst: Float32Array, src: Float32Array, at: number, gain: number) {
  const n = dst.length;
  for (let i = 0; i < src.length; i++) dst[(at + i) % n] += src[i] * gain;
}

const peakOf = (ch: Float32Array[]) => ch.reduce((m, c) => { for (const v of c) m = Math.max(m, Math.abs(v)); return m; }, 1e-9);
/** One-shots: highest sample. */
export const toPeak = (ch: Float32Array[], peak = 0.8) => { const k = peak / peakOf(ch); for (const c of ch) for (let i = 0; i < c.length; i++) c[i] *= k; return ch; };
/** Loops: loudness, with rare spikes rounded off. */
export const toRms = (ch: Float32Array[], rms = 0.1) => {
  let s = 0, n = 0;
  for (const c of ch) { let mean = 0; for (const v of c) mean += v; mean /= c.length; for (let i = 0; i < c.length; i++) { c[i] -= mean; s += c[i] * c[i]; } n += c.length; }
  const k = rms / Math.sqrt(s / n + 1e-18);
  for (const c of ch) for (let i = 0; i < c.length; i++) c[i] = Math.tanh(c[i] * k * 1.1) / 1.1;
  return ch;
};

/** Inverse FFT in place; length a power of two. */
export function ifft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = TAU / len, wr = Math.cos(a), wi = Math.sin(a), h = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = i; k < i + h; k++) {
        const xr = re[k + h] * cr - im[k + h] * ci, xi = re[k + h] * ci + im[k + h] * cr;
        re[k + h] = re[k] - xr; im[k + h] = im[k] - xi; re[k] += xr; im[k] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

/**
 * A whole ensemble playing one endless note, after the PADsynth method of Nasca Octavian Paul: every harmonic is a
 * narrow band of random phase. The real and the imaginary part are two independent takes, left and right.
 */
export function ensemble(rate: number, size: number, f0: number, cents: number, amps: (k: number, f: number) => number, r: Dice): Float32Array[] {
  const re = new Float64Array(size), im = new Float64Array(size);
  const spread = 2 ** (cents / 1200) - 1;
  for (let k = 1; f0 * k < rate * 0.42 && k < 90; k++) {
    const f = f0 * k, a = amps(k, f);
    if (a < 1e-4) continue;
    const w = Math.max(f * spread * k ** -0.25, (rate / size) * 1.2), mid = (f / rate) * size, half = (w / rate) * size;
    for (let b = Math.max(1, Math.floor(mid - half * 3)); b < Math.min(size / 2, mid + half * 3); b++) {
      const x = (b - mid) / half, g = (a * Math.exp(-x * x)) / Math.sqrt(half);
      // Two real signals in one: spectra L + iR
      const p = r() * TAU, q = r() * TAU;
      const lr = Math.cos(p) * g, li = Math.sin(p) * g, rr = Math.cos(q) * g, ri = Math.sin(q) * g;
      re[b] += lr - ri; im[b] += li + rr;
      re[size - b] += lr + ri; im[size - b] += -li + rr;
    }
  }
  ifft(re, im);
  return [Float32Array.from(re), Float32Array.from(im)];
}
