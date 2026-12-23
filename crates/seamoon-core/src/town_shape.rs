//! The figure a town grows into on open ground: strung along a road, a star, a crescent, twin centres, an
//! archipelago of districts or a compact heart. The terrain then bends it further (`city_plan`).

use std::f64::consts::{PI, TAU};

use crate::math::{smoothstep, DVec3};
use crate::noise::{grad_fbm3, hash3a};
use crate::terrain::{R_EARTH, SEED};

/// Directions in which [`Shape::reach`] is tabulated.
const RAYS: usize = 24;
/// Longest arm of any town, in town radii.
pub const MAX_REACH: f64 = 3.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Figure {
    Compact,
    /// Along one road or valley.
    Ribbon,
    /// Fingers along the roads out of town.
    Star,
    /// Bent round a bay or a hill.
    Crescent,
    /// Two centres that have grown together.
    Twin,
    /// Several districts with green between them.
    Cluster,
    /// Reaches out to the cities next to it.
    Belt,
}

#[derive(Clone, Copy, Debug, Default)]
struct Arm {
    angle: f64,
    /// Turn (rad) per town radius.
    bend: f64,
    len: f64,
    width: f64,
}

impl Arm {
    /// How much somebody at `(q, angle)` profits from this road, 0..1.
    fn pull(&self, q: f64, angle: f64) -> f64 {
        let d = angle - self.angle - self.bend * q;
        let lat = if d.cos() > 0.0 { q * d.sin() } else { q };
        (-(lat / self.width).powi(2)).exp() * (1.0 - smoothstep(self.len, self.len + 0.4, q))
    }

    fn at(&self, q: f64) -> (f64, f64) {
        let a = self.angle + self.bend * q;
        (q * a.cos(), q * a.sin())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub figure: Figure,
    arms: [Arm; 6],
    n_arms: usize,
    /// Further centres `(x, z, size)` in town radii.
    cores: [(f64, f64, f64); 3],
    n_cores: usize,
    /// Built-up land as a share of a disc of the town's radius.
    pub area: f64,
    reach: [f32; RAYS],
}

/// Regions where cities stand close enough to grow into one another.
pub fn in_belt(d: DVec3) -> bool {
    grad_fbm3(d.x * 48.0, d.y * 48.0, d.z * 48.0, SEED + 7717, 2, 0.0, 0.0) > 0.09
}

impl Shape {
    /// `size`: 0 village .. 3 metropolis. `low`: bearing of the lowest ground. `links`: bearings of the cities
    /// this one grows towards, and how far it is to the border with them in town radii.
    pub fn of(seed: i32, size: usize, low: f64, coastal: bool, links: &[(f64, f64)]) -> Shape {
        let rnd = |k: i32| hash3a(k, 17, 43, seed);
        use Figure::*;
        let odds: [(Figure, f64); 5] = match size {
            0 => [(Ribbon, 0.46), (Crescent, 0.22), (Star, 0.16), (Compact, 0.16), (Twin, 0.0)],
            1 => [(Ribbon, 0.26), (Crescent, 0.20), (Star, 0.24), (Twin, 0.16), (Compact, 0.14)],
            _ => [(Ribbon, 0.20), (Crescent, 0.17), (Star, 0.24), (Twin, 0.15), (Cluster, 0.17)],
        };
        let mut r = rnd(0);
        let mut figure = Compact;
        for (f, p) in odds {
            if r < p {
                figure = f;
                break;
            }
            r -= p;
        }
        if !links.is_empty() {
            figure = Belt;
        }
        let mut arms: Vec<Arm> = Vec::new();
        let mut cores: Vec<(f64, f64, f64)> = Vec::new();
        // Towns on the coast follow the shore
        let axis = if coastal { low + PI * 0.5 + (rnd(1) - 0.5) * 0.5 } else { rnd(1) * TAU };
        match figure {
            Compact => {}
            Ribbon => {
                let bend = (rnd(2) - 0.5) * 0.7;
                arms.push(Arm { angle: axis, bend, len: 1.5 + 0.3 * rnd(3), width: 0.34 });
                arms.push(Arm { angle: axis + PI, bend: bend * (rnd(4) * 2.0 - 1.0), len: 1.2 + 0.5 * rnd(5), width: 0.34 });
            }
            Star => {
                let n = 3 + (rnd(2) * if size > 1 { 2.99 } else { 1.99 }) as usize;
                for i in 0..n {
                    let k = 10 + i as i32 * 4;
                    arms.push(Arm {
                        angle: axis + (i as f64 + 0.5 * (rnd(k) - 0.5)) * TAU / n as f64,
                        bend: (rnd(k + 1) - 0.5) * 0.7,
                        len: 1.0 + 0.8 * rnd(k + 2),
                        width: 0.25 + 0.05 * rnd(k + 3),
                    });
                }
            }
            Crescent => {
                // Hollow towards the water
                let side = if coastal || rnd(2) < 0.5 { 1.0 } else { -1.0 };
                let bend = side * (0.62 + 0.3 * rnd(3));
                let mid = if coastal { low } else { axis };
                arms.push(Arm { angle: mid + side * (PI * 0.5 + 0.15), bend: -bend, len: 1.5, width: 0.34 });
                arms.push(Arm { angle: mid - side * (PI * 0.5 + 0.15), bend, len: 1.3 + 0.3 * rnd(4), width: 0.34 });
            }
            Twin => {
                let a = Arm { angle: axis, bend: (rnd(2) - 0.5) * 0.4, len: 1.25, width: 0.32 };
                let (x, z) = a.at(1.12 + 0.18 * rnd(3));
                cores.push((x, z, 0.40));
                arms.push(a);
            }
            Cluster => {
                for i in 0..3 {
                    let k = 30 + i * 4;
                    let a = Arm { angle: axis + (i as f64 + 0.5 * (rnd(k) - 0.5)) * TAU / 3.0, bend: 0.0, len: 1.1, width: 0.20 };
                    let (x, z) = a.at(1.02 + 0.25 * rnd(k + 1));
                    cores.push((x, z, 0.30 + 0.08 * rnd(k + 2)));
                    arms.push(a);
                }
            }
            Belt => {
                for (i, &(angle, far)) in links.iter().take(4).enumerate() {
                    let a = Arm { angle, bend: 0.0, len: far.clamp(1.0, MAX_REACH), width: 0.36 };
                    if i < 3 && size > 1 && far > 1.4 {
                        let (x, z) = a.at(far * (0.55 + 0.12 * rnd(54 + i as i32)));
                        cores.push((x, z, 0.34));
                    }
                    arms.push(a);
                }
                if links.len() < 3 {
                    arms.push(Arm { angle: links[0].0 + PI * (0.7 + 0.6 * rnd(60)), bend: (rnd(61) - 0.5) * 0.8, len: 1.0 + 0.4 * rnd(62), width: 0.28 });
                }
            }
        }
        let mut s = Shape { figure, arms: [Arm::default(); 6], n_arms: arms.len(), cores: [(0.0, 0.0, 0.0); 3], n_cores: cores.len(), area: 0.92, reach: [1.0; RAYS] };
        s.arms[..arms.len()].copy_from_slice(&arms);
        s.cores[..cores.len()].copy_from_slice(&cores);
        s.area += arms.iter().map(|a| (a.len - 1.9).max(0.0) * 0.12 + if figure == Belt { (a.len - 1.1).max(0.0) * 0.26 } else { 0.0 }).sum::<f64>();
        s.measure();
        s
    }

    /// How much dearer than usual it is to build at `(x, z)`, in town radii from the centre.
    pub fn toll(&self, x: f64, z: f64) -> f64 {
        if self.n_arms == 0 {
            return 1.0;
        }
        let (q, a) = (x.hypot(z), z.atan2(x));
        let arms = self.arms[..self.n_arms].iter().map(|r| r.pull(q, a)).fold(0.0, f64::max);
        let cores = self.cores().iter().map(|c| (-((x - c.0).powi(2) + (z - c.1).powi(2)) / (c.2 * c.2)).exp()).fold(0.0, f64::max);
        1.95 - 1.42 * arms.max(cores)
    }

    pub fn cores(&self) -> &[(f64, f64, f64)] {
        &self.cores[..self.n_cores]
    }

    /// Outline on open ground: as far in every direction as the same effort goes, for the area of a disc.
    fn measure(&mut self) {
        const DQ: f64 = 0.05;
        let far = |s: &Shape, i: usize, effort: f64| {
            let a = i as f64 * TAU / RAYS as f64;
            let (mut q, mut e) = (0.0, 0.0);
            while q < MAX_REACH {
                e += DQ * s.toll((q + DQ * 0.5) * a.cos(), (q + DQ * 0.5) * a.sin());
                if e > effort {
                    break;
                }
                q += DQ;
            }
            q
        };
        let (mut lo, mut hi) = (0.4, 2.6);
        for _ in 0..8 {
            let m = (lo + hi) * 0.5;
            let area: f64 = (0..RAYS).map(|i| far(self, i, m).powi(2)).sum::<f64>() / RAYS as f64;
            if area < self.area { lo = m } else { hi = m }
        }
        for i in 0..RAYS {
            self.reach[i] = far(self, i, hi) as f32;
        }
    }

    /// Distance from the centre to the edge of town in a direction, in town radii.
    pub fn reach(&self, angle: f64) -> f64 {
        let t = (angle / TAU).rem_euclid(1.0) * RAYS as f64;
        let i = t as usize % RAYS;
        let f = t.fract();
        self.reach[i] as f64 * (1.0 - f) + self.reach[(i + 1) % RAYS] as f64 * f
    }

    /// The longest of these.
    pub fn longest(&self) -> f64 {
        self.reach.iter().fold(0.0f32, |a, &b| a.max(b)) as f64
    }
}

/// Uneven edges: some quarters are more sought after than others.
pub fn patchiness(d: DVec3, radius: f64) -> f64 {
    let k = R_EARTH / (radius * 0.55);
    (grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 5209, 2, 0.0, 0.0) * 1.1).exp()
}
