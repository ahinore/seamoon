//! Ridges and valleys of the high mountains, finer than the ranges themselves: crests, spurs that branch off them, and
//! gullies between the spurs, as running water cuts them. A gully is a wave that runs across the slope, so that its
//! furrows lead downhill; each finer set follows the slope that the coarser ones have left (after Rune Skovbo Johansen's
//! erosion filter), and that is what makes them branch.
//!
//! `CREST_GLSL` in the web crate works out the same field for each pixel: what the mesh is too coarse for far away is
//! shaded all the same, and stays where it is as the mesh gets finer. Only from above 8 km does it draw the gullies more
//! sharply than they are, for the eye has no measure of height from there.

use crate::math::{smoothstep, DVec3};
use crate::terrain::R_EARTH;

/// Crests: wave length and height (m).
const CRESTS: [[f64; 2]; 2] = [[19_000.0, 1500.0], [8_500.0, 560.0]];
/// Longest gully (m), and how many sizes there are, each half of the one before.
const GULLY_M: f64 = 4_800.0;
const GULLIES: i32 = 6;
/// Height of a gully to its width.
const DEEP: f64 = 0.095;

fn hash(x: i32, y: i32, z: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

/// Place in its cell, and for each corner of that its weight.
fn cell(p: DVec3) -> ([i32; 3], [f64; 3], [f64; 3], [f64; 3]) {
    let i = [p.x.floor(), p.y.floor(), p.z.floor()];
    let f = [p.x - i[0], p.y - i[1], p.z - i[2]];
    (i.map(|v| v as i32), f, f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0)), f.map(|t| 30.0 * t * t * (t * (t - 2.0) + 1.0)))
}

/// Noise and its slope.
fn wave(p: DVec3) -> (f64, DVec3) {
    let (i, f, u, du) = cell(p);
    let (mut n, mut d) = (0.0, [0.0; 3]);
    for k in 0..8 {
        let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
        let h = hash(i[0] + o[0], i[1] + o[1], i[2] + o[2]);
        let g = [0, 10, 20].map(|s| ((h >> s) & 1023) as f64 / 511.5 - 1.0);
        let r: [f64; 3] = std::array::from_fn(|a| f[a] - o[a] as f64);
        let w: [f64; 3] = std::array::from_fn(|a| if o[a] == 1 { u[a] } else { 1.0 - u[a] });
        let dw: [f64; 3] = std::array::from_fn(|a| if o[a] == 1 { du[a] } else { -du[a] });
        let v = g[0] * r[0] + g[1] * r[1] + g[2] * r[2];
        n += w[0] * w[1] * w[2] * v;
        d[0] += dw[0] * w[1] * w[2] * v + w[0] * w[1] * w[2] * g[0];
        d[1] += w[0] * dw[1] * w[2] * v + w[0] * w[1] * w[2] * g[1];
        d[2] += w[0] * w[1] * dw[2] * v + w[0] * w[1] * w[2] * g[2];
    }
    (n, DVec3::new(d[0], d[1], d[2]))
}

/// Furrows across `side`: cosine and sine of how far one is from the crest between two of them.
fn furrow(p: DVec3, side: DVec3) -> (f64, f64) {
    let (i, f, u, _) = cell(p);
    let (mut a, mut b) = (0.0, 0.0);
    for k in 0..8 {
        let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
        let h = hash(i[0] + o[0], i[1] + o[1], i[2] + o[2]);
        let w: f64 = (0..3).map(|a| if o[a] == 1 { u[a] } else { 1.0 - u[a] }).product();
        let j: [f64; 3] = std::array::from_fn(|a| f[a] - o[a] as f64 + (((h >> (10 * a)) & 1023) as f64 / 1023.0 - 0.5) * 0.8);
        let (s, c) = ((side.x * j[0] + side.y * j[1] + side.z * j[2]) * std::f64::consts::TAU).sin_cos();
        a += w * c;
        b += w * s;
    }
    let l = (a * a + b * b).sqrt().max(0.50);
    (a / l, b / l)
}

/// How much of a wave a mesh with this spacing can carry.
pub fn carried(wave_m: f64, spacing: f64) -> f64 {
    if spacing > 0.0 { smoothstep(2.0 * spacing, 4.5 * spacing, wave_m) } else { 1.0 }
}

/// Metres above or below the smooth mountain at a direction from the middle of the Earth.
pub fn relief(up: DVec3, spacing: f64) -> f64 {
    let (mut shown, mut slope) = (0.0, DVec3::ZERO);
    // Crests and valley floors keep their height where the slope has no direction
    let (mut bend, mut rest) = (DVec3::ZERO, 0.0);
    for (k, [wave_m, high]) in CRESTS.into_iter().enumerate() {
        let (n, g) = wave(up.scale(R_EARTH / wave_m).add(bend).add(DVec3::new(17.3, 5.1, 9.7).scale(k as f64)));
        // Sharp crests, rounded just enough not to alias
        let a = (n * n + 0.005).sqrt();
        if k == 0 {
            rest = 1.0 - 2.0 * smoothstep(0.04, 0.34, a);
        }
        shown += high * (0.52 - 2.0 * a) * carried(wave_m, spacing);
        let g = g.sub(up.scale(g.dot(up)));
        slope = slope.add(g.scale(-2.0 * high * n / a / wave_m));
        bend = g.scale(0.30);
    }
    let mut wave_m = GULLY_M;
    for o in 0..GULLIES {
        let w = carried(wave_m, spacing);
        if w <= 0.0 {
            break;
        }
        let steep = slope.len();
        // On the flat, water has nowhere to go
        let fade = smoothstep(0.0, 0.40, steep);
        let side = slope.cross(up).scale(1.0 / steep.max(1e-6));
        let (c, s) = furrow(up.scale(R_EARTH / wave_m).add(DVec3::new(3.7, 11.9, 7.3).scale(o as f64)), side.scale(1.0));
        let high = wave_m * DEEP * 0.94f64.powi(o);
        shown += high * (rest + (c - rest) * fade) * w;
        let high = high * fade;
        slope = slope.add(side.scale(-s * high * std::f64::consts::TAU / wave_m * 0.55));
        wave_m *= 0.5;
    }
    shown
}

/// How far up the mountains this is, 0..1: nothing where there are towns.
pub fn share(high: f64) -> f64 {
    smoothstep(1150.0, 2400.0, high)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mountains_have_no_walls() {
        let mut v = Vec::new();
        for k in 0..60 {
            let (la, lo) = ((-60.0 + k as f64 * 2.0).to_radians(), (k as f64 * 37.0).to_radians());
            let m = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
            let (e, _) = crate::settlement::hub_frame(m);
            let h: Vec<f64> = (0..4000).map(|i| relief(m.add(e.scale(i as f64 * 5.0 / R_EARTH)).normalize(), 0.0)).collect();
            v.extend(h.windows(2).map(|w| (w[1] - w[0]).abs() / 5.0));
        }
        v.sort_by(f64::total_cmp);
        let at = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        println!("slope: half {:.2}, 1 in 100 {:.2}, 1 in 1000 {:.2}, most {:.2}", at(0.5), at(0.99), at(0.999), at(1.0));
        assert!(at(0.5) > 0.10 && at(0.99) < 1.4 && at(0.999) < 2.4 && at(1.0) < 7.0);
    }

    #[test]
    #[ignore]
    fn draw() {
        let at = |s: &str| std::env::var(s).ok();
        let v: Vec<f64> = at("AT").unwrap().split(',').map(|x| x.parse().unwrap()).collect();
        let (la, lo, cell) = (v[0].to_radians(), v[1].to_radians(), v[2]);
        let mid = DVec3::new(la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin());
        let (e, n) = crate::settlement::hub_frame(mid);
        let (w, h) = (900usize, 600usize);
        let hs: Vec<(f64, f64)> = (0..w * h).map(|k| {
            let (x, y) = ((k % w) as f64 - 450.0, 300.0 - (k / w) as f64);
            let d = mid.add(e.scale(x * cell / R_EARTH)).add(n.scale(y * cell / R_EARTH)).normalize();
            let z = if at("RAW").is_some() { relief(d, v[3]) + 1200.0 } else { crate::terrain::terrain_height(d.x, d.y, d.z, v[3]) };
            (z, crate::terrain::snow_line(d.y, z, crate::terrain::terrain_moisture(d.x, d.y, d.z)))
        }).collect();
        // A BMP
        let mut out = b"BM".to_vec();
        for v in [54 + w * h * 3, 0, 54, 40, w, h.wrapping_neg(), 1 | 24 << 16, 0, 0, 0, 0, 0, 0] {
            out.extend((v as u32).to_le_bytes());
        }
        let (mut mean, mut dev, mut steep) = (0.0, 0.0f64, 0);
        for k in 0..w * h {
            let (z, sn) = hs[k];
            let (r, u) = (hs[if k % w + 1 < w { k + 1 } else { k }].0, hs[k.saturating_sub(w)].0);
            let (gx, gy) = ((r - z) / cell, (u - z) / cell);
            let l = 1.0 / (1.0 + gx * gx + gy * gy).sqrt();
            let lit = ((gx * 0.75 - gy * 0.45 + 0.42) * l).max(0.0) * 1.3 + 0.16;
            let sw = smoothstep(sn - 200.0, sn + 200.0, z) * (1.0 - smoothstep(0.7, 1.1, gx.hypot(gy)));
            let c = if z < 0.0 { [30.0, 60.0, 110.0] } else { [90.0 + 150.0 * sw, 95.0 + 145.0 * sw, 60.0 + 190.0 * sw] };
            out.extend([c[2], c[1], c[0]].map(|c: f64| (c * lit).min(255.0) as u8));
            mean += z; dev = dev.max(z); steep += (gx.hypot(gy) > 1.0) as usize;
        }
        println!("mean {:.0} top {:.0} steeper than 45 deg {:.1}%", mean / (w * h) as f64, dev, 100.0 * steep as f64 / (w * h) as f64);
        std::fs::write(at("OUT").unwrap(), out).unwrap();
    }
}
