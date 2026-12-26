//! Rugged coasts: drowned valleys that branch far into green hills (rias), deep fjords between high walls, and bays full of
//! steep islands. Like the `wonders` they are rare places where the land has a shape of its own.

use crate::biome::warmth;
use crate::math::{smoothstep, DVec3};
use crate::noise::{grad_fbm3, hash3a};
use crate::terrain::{land_height, terrain_moisture, R_EARTH, SEED};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Ria,
    Fjord,
    /// Towers of limestone standing in a shallow bay.
    Isles,
}

#[derive(Clone, Copy, Debug)]
pub struct Coast {
    pub kind: Kind,
    pub dir: DVec3,
}

const CELL_M: f64 = 430_000.0;
/// Nothing is changed farther from the middle than this.
pub const REACH_M: f64 = 30_000.0;

fn in_cell(c: [i32; 3]) -> Option<Coast> {
    thread_local! {
        static LAST: std::cell::Cell<Option<([i32; 3], Option<Coast>)>> = const { std::cell::Cell::new(None) };
    }
    if let Some((k, w)) = LAST.get() {
        if k == c {
            return w;
        }
    }
    let w = kept(c);
    LAST.set(Some((c, w)));
    w
}

fn kept(c: [i32; 3]) -> Option<Coast> {
    crate::settlement::cached!(4096, [i32; 3], c, Option<Coast>, found(c))
}

fn found(c: [i32; 3]) -> Option<Coast> {
    let h = |n: i32| hash3a(c[0], c[1], c[2], SEED + 2301 + n);
    if h(0) > 0.75 {
        return None;
    }
    let k = R_EARTH / CELL_M;
    let edge = REACH_M / CELL_M;
    let ground = |d: DVec3| land_height(d.x, d.y, d.z, 200.0).0;
    for i in 0..60 {
        let r = |n: i32| h(10 + i * 5 + n);
        let q = DVec3::new(c[0] as f64 + r(0), c[1] as f64 + r(1), c[2] as f64 + r(2)).normalize();
        if [q.x * k - c[0] as f64, q.y * k - c[1] as f64, q.z * k - c[2] as f64].iter().any(|v| *v < edge || *v > 1.0 - edge) {
            continue;
        }
        let h0 = ground(q);
        if !(-60.0..110.0).contains(&h0) || crate::biome::urban_taste(q) > 0.03 {
            continue;
        }
        // Land on one side, sea on the other, nobody living here and nothing else worth seeing
        let (e, n) = crate::settlement::hub_frame(q);
        let ring = (0..16).map(|j| {
            let a = j as f64 * std::f64::consts::TAU / 8.0;
            let m = if j < 8 { 9_000.0 } else { 20_000.0 } / R_EARTH;
            q.add(e.scale(a.cos() * m)).add(n.scale(a.sin() * m)).normalize()
        });
        let (mut land, mut lively) = (0, 0);
        let mut clear = true;
        for p in ring {
            let y = ground(p);
            land += (y > 0.0) as i32;
            lively += (y > 0.0 && crate::biome::urban_taste(p) > 0.10) as i32;
            clear &= crate::biome::cone(p).is_none();
        }
        if !(5..=11).contains(&land) || lively > 0 || !clear || crate::sights::SIGHTS.iter().any(|s| s.what != WHAT[0] && s.what != WHAT[1] && s.what != WHAT[2] && s.dir().dist(q) * R_EARTH < REACH_M + 8_000.0) {
            continue;
        }
        let w = warmth(q.y, 0.0);
        // Green hills and jungle belong to them, and no desert
        if terrain_moisture(q.x, q.y, q.z) < if w < 0.46 { -0.10 } else { 0.05 } {
            continue;
        }
        let kind = if w < 0.46 { Kind::Fjord } else if w > 0.66 { Kind::Isles } else { Kind::Ria };
        return Some(Coast { kind, dir: q });
    }
    None
}

/// What `sights` call them.
pub const WHAT: [&str; 3] = ["リアス海岸", "フィヨルド", "多島海"];

/// The rugged coast whose country this is.
pub fn near(d: DVec3) -> Option<Coast> {
    let k = R_EARTH / CELL_M;
    in_cell([d.x, d.y, d.z].map(|v| (v * k).floor() as i32)).filter(|w| w.dir.dist(d) * R_EARTH < REACH_M)
}

/// How far it shapes the ground here, 0..1. No rivers, lakes, towns or ruins where it does.
pub fn hold(d: DVec3) -> f64 {
    near(d).map_or(0.0, |c| c.hold(d))
}

/// The ground with the coast in it, instead of `h`.
pub fn shape(d: DVec3, h: f64, spacing: f64) -> f64 {
    match near(d) {
        Some(c) if spacing < 3000.0 => {
            // Mountains farther inland and the deep sea stay
            let w = c.hold(d) * (1.0 - smoothstep(420.0, 900.0, h)) * smoothstep(-1500.0, -700.0, h);
            if w <= 0.0 { h } else { h + (c.made(d, h, spacing) - h) * w }
        }
        _ => h,
    }
}

fn noise(d: DVec3, metres: f64, salt: i32, octaves: i32, spacing: f64) -> f64 {
    let k = R_EARTH / metres;
    grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 2350 + salt, octaves as _, metres, spacing)
}

impl Coast {
    fn hold(&self, d: DVec3) -> f64 {
        1.0 - smoothstep(0.62, 0.97, self.dir.dist(d) * R_EARTH / REACH_M)
    }

    fn made(&self, d: DVec3, h: f64, spacing: f64) -> f64 {
        // Lines on which a noise is zero wind and branch as valleys do; bent once more they have no two arms alike
        let bend = |m: f64, by: f64, salt: i32| {
            let v = DVec3::new(noise(d, m, salt, 2, spacing), noise(d, m, salt + 1, 2, spacing), noise(d, m, salt + 2, 2, spacing));
            d.add(v.scale(by / R_EARTH)).normalize()
        };
        // Sea and land lean the same way as before, only less
        let lean = if h > 0.0 { 0.30 * h } else { 0.34 * h };
        let fine = noise(d, 420.0, 30, 4, spacing);
        let y = match self.kind {
            Kind::Ria => {
                let p = bend(5200.0, 2600.0, 0);
                let (a, b, c) = (noise(p, 7200.0, 3, 2, spacing).abs(), noise(p, 2700.0, 4, 2, spacing).abs(), noise(d, 1100.0, 5, 2, spacing).abs());
                let main = smoothstep(0.0, 0.24, a);
                let side = smoothstep(0.0, 0.26, b);
                let gully = smoothstep(0.0, 0.30, c);
                -60.0 + lean + main * (46.0 + 205.0 * side * (0.55 + 0.45 * gully) + 18.0 * gully) + 30.0 * fine * main
            }
            Kind::Fjord => {
                let p = bend(7000.0, 3000.0, 10);
                let (a, b) = (noise(p, 15_000.0, 13, 2, spacing).abs(), noise(p, 6500.0, 14, 2, spacing).abs());
                let crest = noise(d, 2600.0, 15, 4, spacing);
                let trough = smoothstep(0.030, 0.19, a);
                let side = smoothstep(0.02, 0.22, b);
                let high = (560.0 + 0.5 * h.max(0.0) + 520.0 * crest) * smoothstep(-420.0, 60.0, h) + 40.0;
                -190.0 + (high.max(60.0) + 190.0) * trough * (0.30 + 0.70 * side) + 60.0 * fine * trough
            }
            Kind::Isles => {
                let p = bend(1500.0, 420.0, 20);
                let crowd = smoothstep(-0.20, 0.16, noise(d, 5200.0, 23, 2, spacing));
                let n = noise(p, 1150.0, 24, 2, spacing) + 0.35 * noise(p, 420.0, 25, 1, spacing);
                let edge = 0.34 - 0.20 * crowd;
                let tower = smoothstep(edge, edge + 0.075, n);
                let tall = 62.0 + 330.0 * (n - edge).clamp(0.0, 0.45) + 90.0 * noise(d, 1900.0, 26, 1, spacing).max(-0.45);
                let flat = -11.0 + 0.085 * h.clamp(-400.0, 260.0) + 5.0 * noise(d, 900.0, 27, 3, spacing);
                flat + tower * (tall + 24.0 * fine)
            }
        };
        // Low cliffs along the water, and beaches where the ground is flat at the ends of the bays
        let cliff = smoothstep(-0.10, 0.16, noise(d, 700.0, 31, 2, spacing));
        if y > 0.0 { y + (3.0 + 9.0 * cliff) * cliff * (1.0 - (-y / 4.0).exp()) } else { y }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::terrain::terrain_height;

    pub fn all() -> Vec<Coast> {
        let n = (R_EARTH / CELL_M).ceil() as i32;
        (-n..n).flat_map(|x| (-n..n).flat_map(move |y| (-n..n).map(move |z| [x, y, z]))).filter_map(in_cell).collect()
    }

    /// There are some of each kind, their shores are far longer than a straight one, and nothing breaks at their edge.
    #[test]
    fn rugged_coasts_are_rugged() {
        let all = all();
        for k in [Kind::Ria, Kind::Fjord, Kind::Isles] {
            let mine: Vec<_> = all.iter().filter(|c| c.kind == k).collect();
            assert!(mine.len() >= 4, "{} of {k:?}", mine.len());
            let mut best = 0;
            for c in mine.iter().take(12) {
                let (e, n) = crate::settlement::hub_frame(c.dir);
                let at = |x: f64, z: f64, s: f64| {
                    let d = c.dir.add(e.scale(x / R_EARTH)).add(n.scale(z / R_EARTH)).normalize();
                    terrain_height(d.x, d.y, d.z, s)
                };
                // How often sea and land change along lines across it
                let mut turns = 0;
                for j in -6..=6 {
                    let mut was = None;
                    for i in -130..=130 {
                        let land = at(i as f64 * 100.0, j as f64 * 2000.0, 60.0) > 0.0;
                        turns += (was.is_some_and(|w| w != land)) as i32;
                        was = Some(land);
                    }
                }
                best = best.max(turns);
                println!("{k:?} {:.4},{:.4} turns {turns}", c.dir.y.asin().to_degrees(), c.dir.z.atan2(c.dir.x).to_degrees());
                let mut was: Option<f64> = None;
                for i in 0..800 {
                    let h = at(REACH_M * 0.6 + i as f64 * 20.0, 0.0, 20.0);
                    assert!(was.is_none_or(|w| (w - h).abs() < if k == Kind::Isles { 120.0 } else { 60.0 }), "a step of {} m", was.unwrap_or(h) - h);
                    was = Some(h);
                }
            }
            assert!(best > 60, "{k:?} is smooth: {best}");
        }
    }
}
