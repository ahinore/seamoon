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

/// The last four are never asked for: with them four bits cannot leave the table.
const GRAD3: [[f64; 3]; 16] = [
    [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0], [0.0, -1.0, 1.0], [0.0, 1.0, -1.0], [0.0, -1.0, -1.0],
    [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3],
];

/// Which of `GRAD3` stand at the corners of a cell, four bits each: `(12.0 * hash3a(..)) as usize` of the eight corners,
/// `x` first. What the hashes have in common is worked out once.
#[inline(always)]
fn corners(xi: i32, yi: i32, zi: i32, seed: i32) -> u32 {
    let start = FNV_OFFSET ^ (seed as u32);
    let mut out = 0u32;
    for i in 0..2 {
        let mut hx = (start ^ (xi.wrapping_add(i) as u32)).wrapping_mul(0x85eb_ca6b);
        hx ^= hx >> 13;
        for j in 0..2 {
            let mut hy = (hx ^ (yi.wrapping_add(j) as u32)).wrapping_mul(0xc2b2_ae35);
            hy ^= hy >> 16;
            for k in 0..2 {
                let mut h = (hy ^ (zi.wrapping_add(k) as u32)).wrapping_mul(0x27d4_eb2f);
                h ^= h >> 15;
                h = h.wrapping_mul(0x9e37_79b1);
                h ^= h >> 13;
                out |= (((h as u64 * 12) >> 32) as u32) << (4 * (i + 2 * j + 4 * k));
            }
        }
    }
    out
}

/// Cells kept by [`corners_kept`]; one in `KEPT` places each.
const KEPT: usize = 1024;

/// [`corners`], remembered: neighbouring points are asked for one after the other, and share nearly all their cells.
#[inline(always)]
fn corners_kept(xi: i32, yi: i32, zi: i32, seed: i32) -> u32 {
    type Place = std::cell::Cell<([i32; 4], u32)>;
    thread_local! {
        // No seed is this low
        static CELLS: [Place; KEPT] = const { [const { std::cell::Cell::new(([i32::MIN; 4], 0)) }; KEPT] };
    }
    let key = [xi, yi, zi, seed];
    let at = (xi as u32).wrapping_mul(0x9e37_79b1) ^ (yi as u32).wrapping_mul(0x85eb_ca6b) ^ (zi as u32).wrapping_mul(0xc2b2_ae35) ^ (seed as u32).wrapping_mul(0x27d4_eb2f);
    CELLS.with(|c| {
        let place = &c[(at >> 22) as usize & (KEPT - 1)];
        let (k, v) = place.get();
        if k == key {
            return v;
        }
        let v = corners(xi, yi, zi, seed);
        place.set((key, v));
        v
    })
}

#[inline(always)]
pub fn grad_noise3(x: f64, y: f64, z: f64, seed: i32) -> f64 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;
    let (x0, y0, z0) = (x - xi as f64, y - yi as f64, z - zi as f64);
    let (x1, y1, z1) = (x0 - 1.0, y0 - 1.0, z0 - 1.0);
    let u = fade5(x0);
    let v = fade5(y0);
    let w = fade5(z0);

    // What belongs to one thread is slow to get at where threads are emulated, as in the tests on Windows
    let all = if cfg!(target_arch = "wasm32") { corners_kept(xi, yi, zi, seed) } else { corners(xi, yi, zi, seed) };
    let dot = |k: u32, dx: f64, dy: f64, dz: f64| {
        let g = &GRAD3[((all >> (4 * k)) & 15) as usize];
        g[0] * dx + g[1] * dy + g[2] * dz
    };
    let (n000, n100) = (dot(0, x0, y0, z0), dot(1, x1, y0, z0));
    let (n010, n110) = (dot(2, x0, y1, z0), dot(3, x1, y1, z0));
    let (n001, n101) = (dot(4, x0, y0, z1), dot(5, x1, y0, z1));
    let (n011, n111) = (dot(6, x0, y1, z1), dot(7, x1, y1, z1));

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

#[cfg(test)]
mod tests {
    use super::*;

    /// As it was before the hashes were shared and kept.
    fn plain(x: f64, y: f64, z: f64, seed: i32) -> f64 {
        let (xi, yi, zi) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
        let (xf, yf, zf) = (x - xi as f64, y - yi as f64, z - zi as f64);
        let (u, v, w) = (fade5(xf), fade5(yf), fade5(zf));
        let n = |i: i32, j: i32, k: i32| {
            let g = GRAD3[((hash3a(xi + i, yi + j, zi + k, seed) * 12.0) as usize).min(11)];
            g[0] * (xf - i as f64) + g[1] * (yf - j as f64) + g[2] * (zf - k as f64)
        };
        let x = |j, k| n(0, j, k) + (n(1, j, k) - n(0, j, k)) * u;
        let y = |k| x(0, k) + (x(1, k) - x(0, k)) * v;
        (y(0) + (y(1) - y(0)) * w) * 1.15
    }

    #[test]
    fn remembered_noise_is_the_same_to_the_last_bit() {
        let mut s = 1u32;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f64 / u32::MAX as f64 * 2.0 - 1.0
        };
        for k in 0..60_000 {
            let f = 1.4 * 2.0f64.powi(k % 22);
            let (x, y, z, seed) = (r() * f, r() * f, r() * f, 1337 + (k % 7) * 1013);
            // A walk of a few steps through the neighbourhood
            for i in 0..6 {
                let q = i as f64 * 0.21;
                let at = [x + q, y - q, z + q].map(|v| v.floor() as i32);
                assert_eq!(corners_kept(at[0], at[1], at[2], seed), corners(at[0], at[1], at[2], seed));
                assert_eq!(grad_noise3(x + q, y - q, z + q, seed).to_bits(), plain(x + q, y - q, z + q, seed).to_bits());
            }
        }
    }
}
