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

/// Craters of one scale: how high the ground is raised or sunk. They come up between `fade` times `spacing` in radius.
#[inline]
pub fn crater_scale(
    px: f64, py: f64, pz: f64,
    cell_m: f64, d_scale: f64, occupy: f64,
    spacing: f64, fade: [f64; 2], seed_base: i32,
) -> f64 {
    let min_rad = if spacing > 0.0 { fade[0] * spacing } else { 0.0 };
    if 0.40 * cell_m <= min_rad {
        return 0.0;
    }
    let mut sum = 0.0;
    each_crater([px, py, pz], cell_m, occupy, min_rad, 1.8, seed_base, |s, rad, deep| {
        let w = if spacing > 0.0 { smoothstep(min_rad, fade[1] * spacing, rad) } else { 1.0 };
        if w > 0.0 {
            sum += crater_profile(s, rad, rad * (0.04 + 0.14 * deep) * d_scale) * w;
        }
    });
    sum
}

/// Calls `f` with the distance, the radius and the depth (0..1) of every crater that is closer than `reach` radii.
#[inline(always)]
fn each_crater([px, py, pz]: [f64; 3], cell_m: f64, occupy: f64, min_rad: f64, reach: f64, seed_base: i32, mut f: impl FnMut(f64, f64, f64)) {
    let sh = ((400_000.0 / cell_m).log2().round() as i32).max(1);
    let sh2 = (sh - 2).max(0);
    let gx = (px / cell_m).floor() as i32;
    let gy = (py / cell_m).floor() as i32;
    let gz = (pz / cell_m).floor() as i32;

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
                    let rr = reach * rad;
                    let dx1 = px - bx;
                    if dx1 >= rr || dx1 <= -rr { continue; }
                    let dy1 = py - by;
                    if dy1 >= rr || dy1 <= -rr { continue; }
                    let dz1 = pz - bz;
                    if dz1 >= rr || dz1 <= -rr { continue; }
                    let s = (dx1 * dx1 + dy1 * dy1 + dz1 * dz1).sqrt();
                    f(s, rad, hash3a(ix, iy, iz, sb + 2));
                }
            }
        }
    }
}

/// Between the vertices of the finest tiles (m). What is smaller is not in the ground at all, or wheels and feet would
/// stand on something else than what is seen.
const FINEST_M: f64 = 3.5;
const GENTLY: [f64; 2] = [1.8, 12.0];
const SOON: [f64; 2] = [1.6, 5.0];
/// Craters that throw out rocks: size of the cells, share of them, seed.
const BLOCKY: [(f64, f64, i32); 4] = [(5_200.0, 0.40, 600), (1_000.0, 0.38, 700), (260.0, 0.80, 800), (90.0, 0.85, 900)];

pub fn mare(x: f64, y: f64, z: f64) -> f64 {
    smoothstep(0.18, 0.42, fbm3(x * 2.3, y * 2.3, z * 2.3, MOON_SEED, 3))
}

/// How thick rocks lie here, 0..1: young craters have thrown them out, most around the rim.
pub fn blocks(d: crate::math::DVec3) -> f64 {
    let mut most = 0.0f64;
    for (cell, share, seed) in BLOCKY {
        each_crater([d.x * R_MOON, d.y * R_MOON, d.z * R_MOON], cell, share, 9.0, 2.4, MOON_SEED + seed, |s, rad, deep| {
            let r = s / rad;
            let ring = if r < 1.0 { 0.35 + 0.65 * smoothstep(0.55, 1.0, r) } else { 1.0 - smoothstep(1.05, 2.4, r) };
            most = most.max(ring * smoothstep(0.45, 0.95, deep));
        });
    }
    most
}

pub fn moon_height(x: f64, y: f64, z: f64, spacing: f64) -> f64 {
    crate::moon_city::carve_city_ground(x, y, z, moon_height_natural(x, y, z, spacing))
}

/// Terrain before the ground of the cities is shaped.
pub fn moon_height_natural(x: f64, y: f64, z: f64, spacing: f64) -> f64 {
    let spacing = spacing.max(FINEST_M);
    let mare_mask = mare(x, y, z);

    let hf = moon_octave_fade(60.0, spacing);
    let mut h = (ridged3(x * 60.0, y * 60.0, z * 60.0, MOON_SEED + 71, 4) - 0.45)
        * 2400.0 * hf * (1.0 - mare_mask * 0.75);
    let rf = moon_octave_fade(340.0, spacing);
    h += fbm3(x * 340.0, y * 340.0, z * 340.0, MOON_SEED + 77, 3)
        * 260.0 * rf * (1.0 - mare_mask * 0.6);

    let px = x * R_MOON;
    let py = y * R_MOON;
    let pz = z * R_MOON;

    h += crater_scale(px, py, pz, 140_000.0, 0.45, 0.95, spacing, GENTLY, MOON_SEED + 400) * (1.0 - mare_mask * 0.3);
    let craters =
        crater_scale(px, py, pz, 26_000.0, 1.0, 0.42, spacing, GENTLY, MOON_SEED + 500)
        + crater_scale(px, py, pz, 5_200.0, 0.55, 0.40, spacing, GENTLY, MOON_SEED + 600)
        + crater_scale(px, py, pz, 1_000.0, 0.30, 0.38, spacing, GENTLY, MOON_SEED + 700);
    h += craters * (1.0 - mare_mask * 0.8);
    // Swells of the ground and the many small craters that lie on everything
    for (wide, high, seed) in [(1_100.0, 44.0, 81), (260.0, 11.0, 83), (75.0, 2.0, 87)] {
        let f = R_MOON / wide;
        let seen = moon_octave_fade(f, spacing);
        if seen > 0.0 {
            h += fbm3(x * f, y * f, z * f, MOON_SEED + seed, 2) * high * seen * (1.0 - mare_mask * 0.45);
        }
    }
    let small = crater_scale(px, py, pz, 260.0, 1.5, 0.80, spacing, SOON, MOON_SEED + 800)
        + crater_scale(px, py, pz, 90.0, 1.35, 0.90, spacing, SOON, MOON_SEED + 900);
    h + small * (1.0 - mare_mask * 0.25)
}

pub fn moon_color(x: f64, y: f64, z: f64, h: f64, slope: f64) -> [f32; 3] {
    let mare_mask = mare(x, y, z);
    let mut b = 0.50 + 0.10 * (h / 4000.0).clamp(-1.0, 1.0);
    b -= (slope * 0.35).min(0.18);
    let r = (b * (1.0 - mare_mask * 0.40)) as f32;
    let g = (b * (1.0 - mare_mask * 0.36)) as f32;
    let bl = (b * (1.0 - mare_mask * 0.28)) as f32;
    [r, g, bl]
}
