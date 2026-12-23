//! Moon terrain height & regolith albedo (exact deterministic port of moon.ts).

use crate::math::smoothstep;
use crate::noise::{fbm3, hash3a, ridged3};

pub const MOON_SEED: i32 = 4242;
pub const R_MOON: f64 = 1_737_000.0;
pub const MOON_MAX_ELEV: f64 = 10_800.0;

#[inline(always)]
fn moon_octave_fade(freq: f64, spacing: f64) -> f64 {
    if spacing <= 0.0 {
        return 1.0;
    }
    let wl = R_MOON / freq;
    smoothstep(2.0 * spacing, 4.5 * spacing, wl)
}

#[inline(always)]
fn crater_profile(s: f64, radius: f64, depth: f64) -> f64 {
    let r = s / radius;
    if r >= 1.8 {
        return 0.0;
    }
    let bowl = -depth * (1.0 - smoothstep(0.55, 0.95, r));
    let d_rim = (r - 1.0) / 0.22;
    let rim = depth * 0.4 * (-(d_rim * d_rim)).exp();
    let mut v = bowl + rim;
    if radius > 6000.0 {
        let d_pk = r / 0.16;
        v += depth * 0.22 * (-(d_pk * d_pk)).exp();
    }
    v
}

#[inline]
pub fn crater_scale(
    px: f64, py: f64, pz: f64,
    cell_m: f64, d_scale: f64, occupy: f64,
    spacing: f64, seed_base: i32,
) -> f64 {
    // Wider, gentler LOD fade window (1.8..12 * spacing) so geometric craters emerge gradually without popping!
    let min_rad = if spacing > 0.0 { 1.8 * spacing } else { 0.0 };
    if 0.40 * cell_m <= min_rad {
        return 0.0;
    }

    let sh = ((400_000.0 / cell_m).log2().round() as i32).max(1);
    let sh2 = (sh - 2).max(0);
    let gx = (px / cell_m).floor() as i32;
    let gy = (py / cell_m).floor() as i32;
    let gz = (pz / cell_m).floor() as i32;

    let mut sum = 0.0;
    for dz in -1..=1 {
        let iz = gz + dz;
        for dy in -1..=1 {
            let iy = gy + dy;
            for dx in -1..=1 {
                let ix = gx + dx;
                let occ_eff = occupy
                    - (hash3a(ix >> sh, iy >> sh, iz >> sh, seed_base + 91) - 0.5) * 0.30
                    - (hash3a(ix >> sh2, iy >> sh2, iz >> sh2, seed_base + 92) - 0.5) * 0.14;
                let h0 = hash3a(ix, iy, iz, seed_base);
                if h0 > occ_eff {
                    continue;
                }
                let h2 = hash3a(ix, iy, iz, seed_base + 1);
                let h3 = hash3a(ix, iy, iz, seed_base + 2);
                let count = if h2 < 0.12 { if h3 < 0.3 { 3 } else { 2 } } else { 1 };
                let reg = occ_eff - occupy;
                for k in 0..count {
                    let sb = seed_base + 10 * k;
                    let h2k = hash3a(ix, iy, iz, sb + 1);
                    let rad_c = ((0.03 + 0.37 * h2k.powf(2.2)) * (1.0 - 1.2 * reg)).min(0.40);
                    let rad = rad_c * cell_m;
                    if rad <= min_rad {
                        continue;
                    }
                    let jx = hash3a(ix, iy, iz, sb + 3);
                    let jy = hash3a(ix, iy, iz, sb + 4);
                    let jz = hash3a(ix, iy, iz, sb + 5);
                    let bx = (ix as f64 + jx) * cell_m;
                    let by = (iy as f64 + jy) * cell_m;
                    let bz = (iz as f64 + jz) * cell_m;
                    let rr = 1.8 * rad;
                    let dx1 = px - bx;
                    if dx1 >= rr || dx1 <= -rr { continue; }
                    let dy1 = py - by;
                    if dy1 >= rr || dy1 <= -rr { continue; }
                    let dz1 = pz - bz;
                    if dz1 >= rr || dz1 <= -rr { continue; }
                    let s = (dx1 * dx1 + dy1 * dy1 + dz1 * dz1).sqrt();
                    let w = if spacing > 0.0 { smoothstep(1.8 * spacing, 12.0 * spacing, rad) } else { 1.0 };
                    if w > 0.0 {
                        let depth = rad * (0.04 + 0.14 * hash3a(ix, iy, iz, sb + 2)) * d_scale;
                        sum += crater_profile(s, rad, depth) * w;
                    }
                }
            }
        }
    }
    sum
}

pub fn moon_height(x: f64, y: f64, z: f64, spacing: f64) -> f64 {
    crate::structures::carve_city_crater(x, y, z, moon_height_natural(x, y, z, spacing))
}

/// Terrain before the crater cities are carved into it.
pub fn moon_height_natural(x: f64, y: f64, z: f64, spacing: f64) -> f64 {
    let mare = fbm3(x * 2.3, y * 2.3, z * 2.3, MOON_SEED, 3);
    let mare_mask = smoothstep(0.18, 0.42, mare);

    let hf = moon_octave_fade(60.0, spacing);
    let mut h = (ridged3(x * 60.0, y * 60.0, z * 60.0, MOON_SEED + 71, 4) - 0.45)
        * 2400.0 * hf * (1.0 - mare_mask * 0.75);
    let rf = moon_octave_fade(340.0, spacing);
    h += fbm3(x * 340.0, y * 340.0, z * 340.0, MOON_SEED + 77, 3)
        * 260.0 * rf * (1.0 - mare_mask * 0.6);

    let px = x * R_MOON;
    let py = y * R_MOON;
    let pz = z * R_MOON;

    h += crater_scale(px, py, pz, 140_000.0, 0.45, 0.95, spacing, MOON_SEED + 400) * (1.0 - mare_mask * 0.3);
    let craters =
        crater_scale(px, py, pz, 26_000.0, 1.0, 0.42, spacing, MOON_SEED + 500)
        + crater_scale(px, py, pz, 5_200.0, 0.55, 0.40, spacing, MOON_SEED + 600)
        + crater_scale(px, py, pz, 1_000.0, 0.30, 0.38, spacing, MOON_SEED + 700);
    h += craters * (1.0 - mare_mask * 0.8);
    h
}

pub fn moon_color(x: f64, y: f64, z: f64, h: f64, slope: f64) -> [f32; 3] {
    let mare = fbm3(x * 2.3, y * 2.3, z * 2.3, MOON_SEED, 3);
    let mare_mask = smoothstep(0.18, 0.42, mare);
    let mut b = 0.50 + 0.10 * (h / 4000.0).clamp(-1.0, 1.0);
    b -= (slope * 0.35).min(0.18);
    let r = (b * (1.0 - mare_mask * 0.40)) as f32;
    let g = (b * (1.0 - mare_mask * 0.36)) as f32;
    let bl = (b * (1.0 - mare_mask * 0.28)) as f32;
    [r, g, bl]
}
