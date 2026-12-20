//! Deterministic 3D value-noise & gradient-noise on the unit sphere.
//! Bit-exact port of Seamoon's noise.ts for identical continents, canyons, rivers, cities & Moon craters.

use crate::math::smoothstep;

const FNV_OFFSET: u32 = 0x811c_9dc5;
const FNV_PRIME: u32 = 0x0100_0193;

#[inline(always)]
pub fn hash3(x: i32, y: i32, z: i32, seed: i32) -> f64 {
    let mut h = FNV_OFFSET ^ (seed as u32);
    h = (h ^ (x as u32)).wrapping_mul(FNV_PRIME);
    h = (h ^ (y as u32)).wrapping_mul(FNV_PRIME);
    h = (h ^ (z as u32)).wrapping_mul(FNV_PRIME);
    (h as f64) / 4294967295.0
}

#[inline(always)]
pub fn hash3a(x: i32, y: i32, z: i32, seed: i32) -> f64 {
    let mut h = FNV_OFFSET ^ (seed as u32);
    h = (h ^ (x as u32)).wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = (h ^ (y as u32)).wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h = (h ^ (z as u32)).wrapping_mul(0x27d4_eb2f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x9e37_79b1);
    h ^= h >> 13;
    (h as f64) / 4294967296.0
}

#[inline(always)]
fn smooth3(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn fade5(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline(always)]
pub fn value_noise3(x: f64, y: f64, z: f64, seed: i32) -> f64 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;
    let tx = smooth3(x - xi as f64);
    let ty = smooth3(y - yi as f64);
    let tz = smooth3(z - zi as f64);

    let n000 = hash3(xi, yi, zi, seed);
    let n100 = hash3(xi + 1, yi, zi, seed);
    let n010 = hash3(xi, yi + 1, zi, seed);
    let n110 = hash3(xi + 1, yi + 1, zi, seed);
    let n001 = hash3(xi, yi, zi + 1, seed);
    let n101 = hash3(xi + 1, yi, zi + 1, seed);
    let n011 = hash3(xi, yi + 1, zi + 1, seed);
    let n111 = hash3(xi + 1, yi + 1, zi + 1, seed);

    lerp(
        lerp(lerp(n000, n100, tx), lerp(n010, n110, tx), ty),
        lerp(lerp(n001, n101, tx), lerp(n011, n111, tx), ty),
        tz,
    )
}

#[inline]
pub fn fbm3(x: f64, y: f64, z: f64, seed: i32, octaves: i32) -> f64 {
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        sum += amp * value_noise3(x * freq, y * freq, z * freq, seed + o * 1013);
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    (sum / norm) * 2.0 - 1.0
}

#[inline]
pub fn ridged3(x: f64, y: f64, z: f64, seed: i32, octaves: i32) -> f64 {
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let n = 1.0 - (value_noise3(x * freq, y * freq, z * freq, seed + o * 1013) * 2.0 - 1.0).abs();
        sum += amp * n * n;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

const GRAD3: [[f64; 3]; 12] = [
    [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0], [0.0, -1.0, 1.0], [0.0, 1.0, -1.0], [0.0, -1.0, -1.0],
];

#[inline(always)]
fn grad_dot(ix: i32, iy: i32, iz: i32, seed: i32, dx: f64, dy: f64, dz: f64) -> f64 {
    let gi = ((hash3a(ix, iy, iz, seed) * 12.0) as usize).min(11);
    let g = GRAD3[gi];
    g[0] * dx + g[1] * dy + g[2] * dz
}

#[inline(always)]
pub fn grad_noise3(x: f64, y: f64, z: f64, seed: i32) -> f64 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;
    let xf = x - xi as f64;
    let yf = y - yi as f64;
    let zf = z - zi as f64;
    let u = fade5(xf);
    let v = fade5(yf);
    let w = fade5(zf);

    let n000 = grad_dot(xi, yi, zi, seed, xf, yf, zf);
    let n100 = grad_dot(xi + 1, yi, zi, seed, xf - 1.0, yf, zf);
    let n010 = grad_dot(xi, yi + 1, zi, seed, xf, yf - 1.0, zf);
    let n110 = grad_dot(xi + 1, yi + 1, zi, seed, xf - 1.0, yf - 1.0, zf);
    let n001 = grad_dot(xi, yi, zi + 1, seed, xf, yf, zf - 1.0);
    let n101 = grad_dot(xi + 1, yi, zi + 1, seed, xf - 1.0, yf, zf - 1.0);
    let n011 = grad_dot(xi, yi + 1, zi + 1, seed, xf, yf - 1.0, zf - 1.0);
    let n111 = grad_dot(xi + 1, yi + 1, zi + 1, seed, xf - 1.0, yf - 1.0, zf - 1.0);

    let x00 = n000 + (n100 - n000) * u;
    let x10 = n010 + (n110 - n010) * u;
    let x01 = n001 + (n101 - n001) * u;
    let x11 = n011 + (n111 - n011) * u;
    let y0 = x00 + (x10 - x00) * v;
    let y1 = x01 + (x11 - x01) * v;
    (y0 + (y1 - y0) * w) * 1.15
}

#[inline]
pub fn grad_fbm3(
    x: f64, y: f64, z: f64,
    seed: i32,
    octaves: i32,
    base_wl: f64,
    spacing: f64,
) -> f64 {
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let mut a = amp;
        if spacing > 0.0 && base_wl > 0.0 {
            a *= smoothstep(2.0 * spacing, 4.5 * spacing, base_wl / freq);
        }
        if a > 1e-6 {
            sum += a * grad_noise3(x * freq, y * freq, z * freq, seed + o * 1013);
        }
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

#[inline]
pub fn grad_ridged3(
    x: f64, y: f64, z: f64,
    seed: i32,
    octaves: i32,
    base_wl: f64,
    spacing: f64,
) -> f64 {
    // Analytical mean of (1 - |grad_noise3|)^2 is ~0.55.
    // Fading high-frequency octaves toward RIDGED_MEAN (instead of 0.0!) eliminates
    // LOD-dependent DC bias so coastlines & mountain ridges NEVER shift or break apart with distance!
    const RIDGED_MEAN: f64 = 0.55;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let w = if spacing > 0.0 && base_wl > 0.0 {
            smoothstep(2.0 * spacing, 4.5 * spacing, base_wl / freq)
        } else {
            1.0
        };
        if w > 1e-6 {
            let n = 1.0 - grad_noise3(x * freq, y * freq, z * freq, seed + o * 1013).abs().min(1.0);
            sum += amp * (RIDGED_MEAN + w * (n * n - RIDGED_MEAN));
        } else {
            sum += amp * RIDGED_MEAN;
        }
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}
