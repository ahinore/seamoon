/**
 * Deterministic 3D value-noise on the unit sphere (Phase 3 foundation).
 *
 * Everything here is pure: same input dir => same output, on any machine,
 * in any thread (the eventual Worker shares this module). Integers drive the
 * hash so results are exact and free of float drift; double precision holds
 * down to the finest octaves we use (~1 m wavelength at Earth radius, where
 * vertex spacing bottoms out around 0.15 m — comfortable).
 */

const FNV_OFFSET = 0x811c9dc5;
const FNV_PRIME = 0x01000193;

/** 32-bit FNV-1a over three integers + seed. */
function hash3(x: number, y: number, z: number, seed: number): number {
  let h = FNV_OFFSET ^ seed;
  // force unsigned 32-bit ops
  h = Math.imul(h ^ (x | 0), FNV_PRIME);
  h = Math.imul(h ^ (y | 0), FNV_PRIME);
  h = Math.imul(h ^ (z | 0), FNV_PRIME);
  return (h >>> 0) / 4294967295; // [0, 1)
}

/**
 * M11w14: avalanche variant used by the moon's crater lattice.
 *
 * FNV-1a with a single trailing multiply is an AFFINE map over consecutive
 * integer inputs — hash(i+1) − hash(i) is a near-constant 0.0039 — so
 * neighbouring lattice cells got nearly identical randoms: equal-size
 * craters lined up in bead-chain rows (the "too regular" look) and
 * near-constant jitter. This finalizer (murmur-style xor-shift rounds)
 * fully avalanches, breaking the neighbor correlation. Terrain noise keeps
 * plain hash3 so existing terrain/mare values (and the landing regression
 * baseline) stay byte-identical.
 */
export function hash3a(x: number, y: number, z: number, seed: number): number {
  let h = (0x811c9dc5 ^ seed) | 0;
  h = Math.imul(h ^ (x | 0), 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h ^ (y | 0), 0xc2b2ae35);
  h ^= h >>> 16;
  h = Math.imul(h ^ (z | 0), 0x27d4eb2f);
  h ^= h >>> 15;
  h = Math.imul(h, 0x9e3779b1);
  h ^= h >>> 13;
  return (h >>> 0) / 4294967296; // [0, 1)
}

const smooth = (t: number): number => t * t * (3 - 2 * t);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Trilinear value noise in [0,1] at arbitrary 3D position, lattice ~1. */
export function valueNoise3(x: number, y: number, z: number, seed: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const zi = Math.floor(z);
  const tx = smooth(x - xi);
  const ty = smooth(y - yi);
  const tz = smooth(z - zi);

  const n = (dx: number, dy: number, dz: number) =>
    hash3(xi + dx, yi + dy, zi + dz, seed);

  return lerp(
    lerp(
      lerp(n(0, 0, 0), n(1, 0, 0), tx),
      lerp(n(0, 1, 0), n(1, 1, 0), tx),
      ty,
    ),
    lerp(
      lerp(n(0, 0, 1), n(1, 0, 1), tx),
      lerp(n(0, 1, 1), n(1, 1, 1), tx),
      ty,
    ),
    tz,
  );
}

/**
 * Fractal Brownian motion (sum of octaves) in [-1, 1]-ish range.
 * `lacunarity` 2, `gain` 0.5 by default.
 */
export function fbm3(
  x: number,
  y: number,
  z: number,
  seed: number,
  octaves = 6,
  lacunarity = 2,
  gain = 0.5,
): number {
  let amp = 1;
  let freq = 1;
  let sum = 0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += amp * valueNoise3(x * freq, y * freq, z * freq, seed + o * 1013);
    norm += amp;
    amp *= gain;
    freq *= lacunarity;
  }
  return sum / norm * 2 - 1; // center to [-1, 1]
}

/** Ridged multifractal (0 at valley floors, sharp 1 at crests), [0, 1]. */
export function ridged3(
  x: number,
  y: number,
  z: number,
  seed: number,
  octaves = 6,
  lacunarity = 2,
  gain = 0.5,
): number {
  let amp = 1;
  let freq = 1;
  let sum = 0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    const n = 1 - Math.abs(valueNoise3(x * freq, y * freq, z * freq, seed + o * 1013) * 2 - 1);
    sum += amp * n * n;
    norm += amp;
    amp *= gain;
    freq *= lacunarity;
  }
  return sum / norm;
}

/** Cheap deterministic scalar hash on the unit sphere direction, [0,1]. */
export function dirHash(dir: { x: number; y: number; z: number }, seed: number): number {
  // quantize the direction finely (1e-7 rad ~ 0.6 m at Earth radius)
  return hash3(
    Math.round(dir.x * 1e7),
    Math.round(dir.y * 1e7),
    Math.round(dir.z * 1e7),
    seed,
  );
}

/**
 * Public integer-lattice hash in [0,1) — the raw cell hash used by
 * valueNoise3. Exposed for procedural scattering that addresses lattice
 * cells directly (moon craters, future vegetation/rock placement).
 */
export function hash3i(x: number, y: number, z: number, seed: number): number {
  return hash3(x, y, z, seed);
}

// ---------------------------------------------------------------------------
// 3D gradient (Perlin-style) noise
// ---------------------------------------------------------------------------

const fade5 = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10);

const smoothstep01 = (e0: number, e1: number, x: number): number => {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
};

/**
 * The 12 canonical Perlin 3D edge gradients: every (±1,±1,0) permutation.
 * Unit length, so no normalization is needed at sampling time.
 */
const GRAD3 = new Float64Array([
  1, 1, 0, -1, 1, 0, 1, -1, 0, -1, -1, 0,
  1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, -1,
  0, 1, 1, 0, -1, 1, 0, 1, -1, 0, -1, -1,
]);

/** Dot of the corner's pseudo-random gradient with the offset from it. */
function gradDot(ix: number, iy: number, iz: number, seed: number, dx: number, dy: number, dz: number): number {
  let gi = (hash3a(ix, iy, iz, seed) * 12) | 0;
  if (gi > 11) gi = 11;
  const g = gi * 3;
  return GRAD3[g] * dx + GRAD3[g + 1] * dy + GRAD3[g + 2] * dz;
}

/**
 * 3D gradient noise in roughly [-1, 1] (scaled by 1.15 to use the full
 * range). Quintic Hermite fade + the 12 canonical edge gradients selected
 * by the avalanche hash `hash3a`, so neighbouring lattice cells are
 * uncorrelated (no axis-aligned value-noise artefacts) and the field is
 * C2-continuous at cell borders.
 */
export function gradNoise3(x: number, y: number, z: number, seed: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const zi = Math.floor(z);
  const xf = x - xi;
  const yf = y - yi;
  const zf = z - zi;
  const u = fade5(xf);
  const v = fade5(yf);
  const w = fade5(zf);

  const n000 = gradDot(xi, yi, zi, seed, xf, yf, zf);
  const n100 = gradDot(xi + 1, yi, zi, seed, xf - 1, yf, zf);
  const n010 = gradDot(xi, yi + 1, zi, seed, xf, yf - 1, zf);
  const n110 = gradDot(xi + 1, yi + 1, zi, seed, xf - 1, yf - 1, zf);
  const n001 = gradDot(xi, yi, zi + 1, seed, xf, yf, zf - 1);
  const n101 = gradDot(xi + 1, yi, zi + 1, seed, xf - 1, yf, zf - 1);
  const n011 = gradDot(xi, yi + 1, zi + 1, seed, xf, yf - 1, zf - 1);
  const n111 = gradDot(xi + 1, yi + 1, zi + 1, seed, xf - 1, yf - 1, zf - 1);

  const x00 = n000 + (n100 - n000) * u;
  const x10 = n010 + (n110 - n010) * u;
  const x01 = n001 + (n101 - n001) * u;
  const x11 = n011 + (n111 - n011) * u;
  const y0 = x00 + (x10 - x00) * v;
  const y1 = x01 + (x11 - x01) * v;
  return (y0 + (y1 - y0) * w) * 1.15;
}

/**
 * Gradient-noise fBm, roughly [-1, 1].
 *
 * Per-octave anti-aliasing: when `spacing > 0 && baseWl > 0` an octave whose
 * ground wavelength `baseWl / freq` falls below ~4 vertex spacings fades out
 * (`smoothstep(2*spacing, 4*spacing, wl)`). The normalization divisor always
 * sums the FULL theoretical amplitude — fading an octave out reduces detail
 * without shifting the mean, so coarse LOD tiles never drift up/down and
 * tile borders stay seamless.
 */
export function gradFbm3(
  x: number,
  y: number,
  z: number,
  seed: number,
  octaves = 6,
  lacunarity = 2,
  gain = 0.5,
  baseWl = 0,
  spacing = 0,
): number {
  let amp = 1;
  let freq = 1;
  let sum = 0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    let a = amp;
    if (spacing > 0 && baseWl > 0) {
      a *= smoothstep01(2 * spacing, 4 * spacing, baseWl / freq);
    }
    if (a > 1e-6) {
      sum += a * gradNoise3(x * freq, y * freq, z * freq, seed + o * 1013);
    }
    norm += amp;
    amp *= gain;
    freq *= lacunarity;
  }
  return sum / norm;
}

/**
 * Gradient-noise ridged multifractal in [0, 1] (sharp crests, flat valleys).
 * Same anti-aliasing / normalization contract as gradFbm3.
 */
export function gradRidged3(
  x: number,
  y: number,
  z: number,
  seed: number,
  octaves = 6,
  lacunarity = 2,
  gain = 0.5,
  baseWl = 0,
  spacing = 0,
): number {
  let amp = 1;
  let freq = 1;
  let sum = 0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    let a = amp;
    if (spacing > 0 && baseWl > 0) {
      a *= smoothstep01(2 * spacing, 4 * spacing, baseWl / freq);
    }
    if (a > 1e-6) {
      const n = 1 - Math.min(1, Math.abs(gradNoise3(x * freq, y * freq, z * freq, seed + o * 1013)));
      sum += a * n * n;
    }
    norm += amp;
    amp *= gain;
    freq *= lacunarity;
  }
  return sum / norm;
}
