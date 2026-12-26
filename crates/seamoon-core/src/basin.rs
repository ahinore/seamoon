//! Basins of great rivers in the tropics, as the Amazon has one: a plain under dense jungle, a brown river almost a
//! kilometre wide that winds through it around islands, side arms, and the bends it has left, now still lakes. The water
//! itself is that of `rivers`, which asks here how it runs. Like the `coasts` they are rare.

use crate::biome::warmth;
use crate::math::{smoothstep, DVec3};
use crate::noise::{grad_fbm3, hash3a};
use crate::terrain::{land_height, terrain_moisture, R_EARTH, SEED};

#[derive(Clone, Copy, Debug)]
pub struct Basin {
    pub dir: DVec3,
    /// Height of the water, the same everywhere (m above the sea).
    pub level: f64,
}

const CELL_M: f64 = 900_000.0;
/// Nothing is changed farther from the middle than this.
pub const REACH_M: f64 = 52_000.0;
/// What `sights` call them.
pub const WHAT: &str = "大河の密林";

fn in_cell(c: [i32; 3]) -> Option<Basin> {
    thread_local! {
        static LAST: std::cell::Cell<Option<([i32; 3], Option<Basin>)>> = const { std::cell::Cell::new(None) };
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

fn kept(c: [i32; 3]) -> Option<Basin> {
    crate::settlement::cached!(1024, [i32; 3], c, Option<Basin>, found(c))
}

fn found(c: [i32; 3]) -> Option<Basin> {
    let k = R_EARTH / CELL_M;
    // Too far from the equator, or not on the ground at all
    let y = [c[1] as f64 / k, (c[1] + 1) as f64 / k];
    if y[0] > 0.45 || y[1] < -0.45 {
        return None;
    }
    let edge = REACH_M / CELL_M;
    let ground = |d: DVec3| land_height(d.x, d.y, d.z, 400.0).1;
    for i in 0..160 {
        let r = |n: i32| hash3a(c[0], c[1], c[2], SEED + 2511 + i * 5 + n);
        let mut q = DVec3::new(c[0] as f64 + r(0), c[1] as f64 + r(1), c[2] as f64 + r(2)).normalize();
        if warmth(q.y, 450.0) < 0.76 || terrain_moisture(q.x, q.y, q.z) < 0.07 || !(15.0..620.0).contains(&ground(q)) {
            continue;
        }
        // Onto the course of the great river
        for _ in 0..3 {
            q = crate::rivers::to_course(q);
        }
        if [q.x * k - c[0] as f64, q.y * k - c[1] as f64, q.z * k - c[2] as f64].iter().any(|v| *v < edge || *v > 1.0 - edge) {
            continue;
        }
        let h0 = ground(q);
        let (e, n) = crate::settlement::hub_frame(q);
        let ring = (0..24).map(|j| {
            let a = j as f64 * std::f64::consts::TAU / 8.0 + (j / 8) as f64 * 0.26;
            let m = [16_000.0, 32_000.0, 48_000.0][j / 8] / R_EARTH;
            q.add(e.scale(a.cos() * m)).add(n.scale(a.sin() * m)).normalize()
        });
        let mut fits = (10.0..620.0).contains(&h0);
        let mut mean = 0.0;
        for (j, p) in ring.enumerate() {
            // Mountains may stand around it
            let h = ground(p);
            mean += h.min(700.0) / 24.0;
            fits &= (4.0..[900.0, 1300.0, 2300.0][j / 8]).contains(&h) && crate::biome::cone(p).is_none() && crate::coasts::near(p).is_none() && !crate::wonders::keep_clear(p) && terrain_moisture(p.x, p.y, p.z) > 0.03;
            if !fits {
                break;
            }
        }
        if !fits || crate::sights::SIGHTS.iter().any(|s| s.what != WHAT && s.dir().dist(q) * R_EARTH < REACH_M + 4_000.0) {
            continue;
        }
        // The river goes through, and not round in a ring
        let goes = |side: f64| {
            let (mut p, mut was) = (q, q);
            for step in 0..28 {
                let ahead = if step == 0 { crate::rivers::course_way(q).scale(side) } else { p.sub(was).normalize() };
                was = p;
                p = crate::rivers::to_course(p.add(ahead.scale(1_600.0 / R_EARTH)).normalize());
            }
            p
        };
        let (a, b) = (goes(1.0), goes(-1.0));
        if a.dist(q) * R_EARTH < 24_000.0 || b.dist(q) * R_EARTH < 24_000.0 || a.dist(b) * R_EARTH < 30_000.0 {
            continue;
        }
        return Some(Basin { dir: q, level: (mean.min(h0) - 25.0).clamp(24.0, 480.0).round() });
    }
    None
}

/// The basin whose country this is.
pub fn near(d: DVec3) -> Option<Basin> {
    if d.y.abs() > 0.46 {
        return None;
    }
    let k = R_EARTH / CELL_M;
    in_cell([d.x, d.y, d.z].map(|v| (v * k).floor() as i32)).filter(|b| b.dir.dist(d) * R_EARTH < REACH_M)
}

/// How far it shapes the ground here, 0..1. No towns or ruins where it does.
pub fn hold(d: DVec3) -> f64 {
    near(d).map_or(0.0, |b| b.hold(d))
}

fn noise(d: DVec3, metres: f64, salt: i32, octaves: i32, spacing: f64) -> f64 {
    let k = R_EARTH / metres;
    grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 2560 + salt, octaves as _, metres, spacing)
}

/// A bend that the river has cut off: metres from the middle of its water, and half its width.
fn oxbow(d: DVec3) -> Option<(f64, f64)> {
    let s = crate::biome::spot(d, 6_000.0, 1_500.0, 0.92, 2531)?;
    let (e, n) = crate::settlement::hub_frame(s.dir);
    let v = d.sub(s.dir).scale(R_EARTH);
    let (x, y) = (v.dot(e), v.dot(n));
    let radius = 450.0 + 620.0 * s.rnd[0];
    // Open to one side
    let mid = s.rnd[1] * std::f64::consts::TAU;
    let a = (y.atan2(x) - mid + 3.0 * std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    let most = 1.75 + 0.55 * s.rnd[2];
    let r = x.hypot(y);
    let along = (a.abs() - most).max(0.0);
    let dist = if along > 0.0 {
        let b = mid + most * a.signum();
        (x - radius * b.cos()).hypot(y - radius * b.sin())
    } else {
        (r - radius).abs()
    };
    // Narrower towards its ends
    let half = (60.0 + 50.0 * s.rnd[1]) * (1.0 - 0.45 * smoothstep(0.55, 1.0, a.abs() / most));
    Some((dist + 26.0 * noise(d, 420.0, 11, 2, 0.0), half))
}

impl Basin {
    pub fn hold(&self, d: DVec3) -> f64 {
        1.0 - smoothstep(0.66, 0.97, self.dir.dist(d) * R_EARTH / REACH_M)
    }

    /// The plain without its water: low by the river, and a little higher where floods do not come.
    pub fn ground(&self, d: DVec3, spacing: f64) -> f64 {
        self.level + 4.2 + 2.0 * noise(d, 800.0, 0, 3, spacing) + 24.0 * smoothstep(0.02, 0.42, noise(d, 8_500.0, 1, 3, spacing))
    }

    /// Bends the course of a river as the plain lets it wander (m).
    pub fn wander(&self, d: DVec3) -> DVec3 {
        let v = |s: i32| noise(d, 6_800.0, s, 2, 0.0);
        DVec3::new(v(5), v(6), v(7)).scale(4_300.0 * self.hold(d))
    }

    /// Half the width of the great river at a point of its course, and how much of an island lies at `d`.
    pub fn trunk(&self, c: DVec3, d: DVec3) -> (f64, f64) {
        (480.0 + 260.0 * noise(c, 7_000.0, 8, 1, 0.0), smoothstep(0.24, 0.36, noise(d, 1_500.0, 9, 2, 0.0)))
    }

    /// The still arm at `d`, if one is near.
    pub fn arm(&self, d: DVec3) -> Option<(f64, f64)> {
        if self.hold(d) < 0.9 { None } else { oxbow(d).filter(|o| o.0 < o.1 + 170.0) }
    }
}

/// Is this the still water of an old arm, where lilies float?
pub fn still(d: DVec3) -> bool {
    near(d).and_then(|b| b.arm(d)).is_some_and(|o| o.0 < o.1 * 0.8) && crate::rivers::near(d)[0].is_none_or(|s| s.water() < 0.1)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::terrain::terrain_height;

    pub fn all() -> Vec<Basin> {
        let n = (R_EARTH / CELL_M).ceil() as i32;
        (-n..n).flat_map(|x| (-n..n).flat_map(move |y| (-n..n).map(move |z| [x, y, z]))).filter_map(in_cell).collect()
    }

    /// There are some; each has a wide river, water in its old arms, and jungle on most of the ground; and nothing breaks at
    /// its edge.
    #[test]
    fn basins_are_jungle_by_a_great_river() {
        let all = all();
        for b in &all {
            println!("{:.4},{:.4} level {}", b.dir.y.asin().to_degrees(), b.dir.z.atan2(b.dir.x).to_degrees(), b.level);
        }
        assert!((3..40).contains(&all.len()), "{} basins", all.len());
        for b in all.iter().take(8) {
            let (e, n) = crate::settlement::hub_frame(b.dir);
            let at = |x: f64, y: f64| b.dir.add(e.scale(x / R_EARTH)).add(n.scale(y / R_EARTH)).normalize();
            let (mut wet, mut arms, mut wood, mut jungle, mut total) = (0, 0, 0, 0, 0);
            for i in 0..90 {
                for j in 0..90 {
                    let d = at((i as f64 - 44.5) * 600.0, (j as f64 - 44.5) * 600.0);
                    if d.dist(b.dir) * R_EARTH > 30_000.0 {
                        continue;
                    }
                    total += 1;
                    let h = terrain_height(d.x, d.y, d.z, 6.0);
                    assert!((b.level - 3.0..b.level + 60.0).contains(&h), "{h} m over a river at {}", b.level);
                    let s = crate::biome::site(d, h, 0.0);
                    wet += (s.river > 0.45) as i32;
                    arms += still(d) as i32;
                    wood += (s.forest > 0.5) as i32;
                    jungle += (s.biome() == crate::biome::Biome::Rainforest) as i32;
                }
            }
            println!("water {wet}, arms {arms}, forest {wood}, jungle {jungle} of {total}");
            assert!(wet * 100 > total * 2 && arms > 5 && wood * 100 > total * 72 && jungle * 100 > total * 72);
            for a in 0..64 {
                let (s, c) = (a as f64 / 64.0 * std::f64::consts::TAU).sin_cos();
                let mut was = None;
                for m in 0..90 {
                    let r = REACH_M * (0.60 + 0.42 * m as f64 / 90.0);
                    let p = at(c * r, s * r);
                    let h = terrain_height(p.x, p.y, p.z, 6.0);
                    if let Some(w) = was {
                        let step: f64 = h - w;
                        assert!(step.abs() < 320.0, "{step} m in 240 at the edge");
                    }
                    was = Some(h);
                }
            }
        }
    }
}
