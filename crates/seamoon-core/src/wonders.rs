//! Great canyons and great waterfalls: rare places where the land has a shape of its own.

use crate::math::{smoothstep, DVec3};
use crate::noise::{grad_fbm3, hash3a};
use crate::terrain::{land_height, terrain_moisture, R_EARTH, SEED};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Canyon,
    Falls,
}

#[derive(Clone, Copy, Debug)]
pub struct Wonder {
    pub kind: Kind,
    pub dir: DVec3,
    /// Downstream, and to the side of it.
    pub along: DVec3,
    pub across: DVec3,
    /// Height of the country before, and of the water above the falls.
    pub h0: f64,
    rnd: [f64; 3],
}

const CELL_M: f64 = 560_000.0;
/// Nothing is changed farther from the middle than this.
const REACH_M: f64 = 33_500.0;

/// Falls: half the width of the river there, and how deep it drops.
pub const HALF_M: f64 = 560.0;
pub const DROP_M: f64 = 95.0;
/// The island that divides them: middle and half width across.
const ISLE: (f64, f64) = (205.0, 62.0);

/// How the land lies at a point: height, share of water, bare rock, and how far all of this holds (0..1).
struct Lie {
    h: f64,
    water: f64,
    rock: f64,
    hold: f64,
}

fn cell_of(d: DVec3) -> [i32; 3] {
    let k = R_EARTH / CELL_M;
    [d.x, d.y, d.z].map(|v| (v * k).floor() as i32)
}

fn in_cell(c: [i32; 3]) -> Option<Wonder> {
    thread_local! {
        // Neighbouring points ask for the same cell over and over
        static LAST: std::cell::Cell<Option<([i32; 3], Option<Wonder>)>> = const { std::cell::Cell::new(None) };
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

fn kept(c: [i32; 3]) -> Option<Wonder> {
    crate::settlement::cached!(4096, [i32; 3], c, Option<Wonder>, found(c))
}

fn found(c: [i32; 3]) -> Option<Wonder> {
    let h = |n: i32| hash3a(c[0], c[1], c[2], SEED + 2101 + n);
    if h(0) > 0.5 {
        return None;
    }
    let k = R_EARTH / CELL_M;
    let edge = REACH_M / CELL_M;
    for i in 0..10 {
        let r = |n: i32| h(10 + i * 7 + n);
        let q = DVec3::new(c[0] as f64 + r(0), c[1] as f64 + r(1), c[2] as f64 + r(2)).normalize();
        if [q.x * k - c[0] as f64, q.y * k - c[1] as f64, q.z * k - c[2] as f64].iter().any(|v| *v < edge || *v > 1.0 - edge) {
            continue;
        }
        let ground = |d: DVec3| land_height(d.x, d.y, d.z, 60.0).0;
        let h0 = ground(q);
        let moist = terrain_moisture(q.x, q.y, q.z);
        let kind = if moist < -0.02 { Kind::Canyon } else { Kind::Falls };
        if kind == Kind::Canyon && h(1) > 0.45 {
            // They would be everywhere in the dry countries
            return None;
        }
        let (low, high, ring, spread) = match kind {
            Kind::Canyon => (380.0, 900.0, 24_000.0, 620.0),
            Kind::Falls => (150.0, 1000.0, 13_000.0, 470.0),
        };
        let warm = crate::biome::warmth(q.y, h0);
        if !(low..high).contains(&h0) || warm < 0.30 {
            continue;
        }
        let (e, n) = crate::settlement::hub_frame(q);
        let level = (0..12).all(|j| {
            let a = j as f64 * std::f64::consts::TAU / 12.0;
            [0.5, 1.0].iter().all(|f| {
                let p = q.add(e.scale(a.cos() * ring * f / R_EARTH)).add(n.scale(a.sin() * ring * f / R_EARTH)).normalize();
                let y = ground(p);
                y > 60.0 && (y - h0).abs() < spread && crate::biome::cone(p).is_none()
            })
        });
        if !level {
            continue;
        }
        let a = r(3) * std::f64::consts::TAU;
        let along = e.scale(a.cos()).add(n.scale(a.sin()));
        return Some(Wonder { kind, dir: q, along, across: along.cross(q).normalize(), h0, rnd: [r(4), r(5), r(6)] });
    }
    None
}

/// The wonder whose country this is.
pub fn near(d: DVec3) -> Option<Wonder> {
    in_cell(cell_of(d)).filter(|w| w.dir.dist(d) * R_EARTH < REACH_M)
}

/// No towns here.
pub fn keep_clear(d: DVec3) -> bool {
    near(d).is_some_and(|w| {
        let (s, t) = w.local(d);
        match w.kind {
            Kind::Canyon => (s / 27_000.0).hypot(t / 12_500.0) < 1.0,
            Kind::Falls => s.hypot(t) < 13_500.0,
        }
    })
}

/// The ground with the wonder in it, instead of `h`.
pub fn shape(d: DVec3, h: f64, spacing: f64) -> f64 {
    match near(d) {
        Some(w) if spacing < 3000.0 => w.lie(d, h, spacing).h,
        _ => h,
    }
}

/// Water, bare rock, and how little of the usual rivers and lakes is left.
pub fn cover(d: DVec3) -> Option<(f64, f64, f64)> {
    let w = near(d)?;
    let l = w.lie(d, w.h0, 0.0);
    (l.hold > 0.0).then_some((l.water, l.rock, l.hold))
}

/// Way of the water (m/s) and how white it is.
pub fn flow(d: DVec3) -> Option<(DVec3, f64)> {
    let w = near(d)?;
    let l = w.lie(d, w.h0, 0.0);
    if l.water <= 0.0 {
        return None;
    }
    let (s, t) = w.local(d);
    Some(match w.kind {
        Kind::Canyon => {
            let veer = w.bend(s).1;
            (w.along.add(w.across.scale(veer)).normalize().scale(2.4), 0.12)
        }
        Kind::Falls => {
            let past = s - w.lip(t);
            // Slow in the lakes, faster towards the edge, wild below it
            let fast = if past < 0.0 { 0.5 + 1.5 * smoothstep(-5000.0, -900.0, s) + 3.0 * smoothstep(-420.0, 0.0, past) } else { 0.4 + 2.8 * smoothstep(7600.0, 5200.0, s) };
            let white = if past < 0.0 { smoothstep(-330.0, -30.0, past) * 0.75 } else { 0.95 * smoothstep(420.0, 60.0, past) + 0.25 * smoothstep(2600.0, 900.0, s) };
            (w.along.scale(fast), white)
        }
    })
}

impl Wonder {
    /// Metres downstream and across.
    pub fn local(&self, d: DVec3) -> (f64, f64) {
        let r = d.sub(self.dir);
        (r.dot(self.along) * R_EARTH, r.dot(self.across) * R_EARTH)
    }

    pub fn at(&self, s: f64, t: f64) -> DVec3 {
        self.dir.add(self.along.scale(s / R_EARTH)).add(self.across.scale(t / R_EARTH)).normalize()
    }

    fn lie(&self, d: DVec3, h: f64, spacing: f64) -> Lie {
        let (s, t) = self.local(d);
        match self.kind {
            Kind::Canyon => self.canyon(d, s, t, h, spacing),
            Kind::Falls => self.falls(s, t, h, spacing),
        }
    }

    /// Where the river of the canyon runs, and how steeply it veers.
    pub fn bend(&self, s: f64) -> (f64, f64) {
        let (a, b) = (s / 3900.0 + 6.0 * self.rnd[0], s / 1650.0 + 6.0 * self.rnd[1]);
        (1700.0 * a.sin() + 520.0 * b.sin(), 1700.0 / 3900.0 * a.cos() + 520.0 / 1650.0 * b.cos())
    }

    /// Half the width from rim to rim.
    pub fn half_width(&self, s: f64) -> f64 {
        (3300.0 + 700.0 * (s / 5200.0 + 6.0 * self.rnd[2]).sin()) * (0.15 + 0.85 * smoothstep(23_000.0, 14_000.0, s.abs()))
    }

    fn canyon(&self, d: DVec3, s: f64, t: f64, h: f64, spacing: f64) -> Lie {
        let hold = 1.0 - smoothstep(0.55, 1.0, (s / 33_000.0).hypot(t / 17_000.0));
        if hold <= 0.0 {
            return Lie { h, water: 0.0, rock: 0.0, hold };
        }
        // A tableland, and the canyon cut into it
        // Its rim stays below the clouds
        let lift = (1180.0 - self.h0).clamp(280.0, 560.0);
        let rim = self.h0 + lift;
        let top = h + (rim + 0.32 * (h - self.h0) - h) * hold;
        let depth = (rim - 90.0) * smoothstep(23_000.0, 16_500.0, s.abs());
        let floor = self.h0 + lift * hold - depth;
        let (mid, veer) = self.bend(s);
        let off = (t - mid).abs() / (1.0 + veer * veer).sqrt();
        let x = off / self.half_width(s);
        let k = R_EARTH / 2700.0;
        let side = grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 2203, 3, 2700.0, spacing);
        let k = R_EARTH / 640.0;
        let nook = grad_fbm3(d.x * k, d.y * k, d.z * k, SEED + 2207, 3, 640.0, spacing);
        // Side valleys and buttes: the same steps, drawn along crooked lines
        let u = x + (0.85 * side + 0.10 * nook) * smoothstep(0.05, 0.34, x) + 0.02 * nook * smoothstep(0.02, 0.08, x);
        // They do not reach down to the river
        let u = u.max(x.min(0.16 + 0.2 * x));
        let q = if u < 0.026 {
            0.0
        } else if u < 0.12 {
            0.27 * smoothstep(0.0, 1.0, (u - 0.026) / 0.094).powf(0.8)
        } else if u < 0.40 {
            0.27 + 0.07 * (u - 0.12) / 0.28
        } else {
            let y = ((u - 0.40) / 0.60).min(1.0) * 4.0;
            let (n, f) = (y.floor().min(3.0), y - y.floor().min(3.0));
            0.34 + 0.66 * (n + 0.24 * f + 0.76 * smoothstep(0.70, 0.84, f)) / 4.0
        };
        let water = (1.0 - smoothstep(58.0, 74.0, off)) * (1.0 - smoothstep(13_500.0, 15_000.0, s.abs()));
        let rock = smoothstep(0.02, 0.05, u) * (1.0 - smoothstep(0.98, 1.06, u)) * smoothstep(120.0, 420.0, depth) * hold;
        Lie { h: floor + q * (top - floor), water, rock, hold }
    }

    /// The edge of the falls, a horseshoe open downstream.
    pub fn lip(&self, t: f64) -> f64 {
        let x = (t / HALF_M).clamp(-1.0, 1.0);
        -290.0 * (1.0 - x * x) + 5.0 * (t / 24.0).sin() + 2.5 * (t / 9.0 + 1.0).sin()
    }

    /// Does water run over the edge there?
    pub fn runs(&self, t: f64) -> bool {
        t.abs() < HALF_M - 8.0 && (t - ISLE.0).abs() > ISLE.1
    }

    pub fn below(&self) -> f64 { self.h0 - DROP_M }

    fn falls(&self, s: f64, t: f64, h: f64, spacing: f64) -> Lie {
        let hold = 1.0 - smoothstep(11_500.0, 15_500.0, s.hypot(t));
        if hold <= 0.0 {
            return Lie { h, water: 0.0, rock: 0.0, hold };
        }
        let (above, below) = (self.h0, self.below());
        // The gorge, and the lake it ends in
        let mid = |s: f64| 760.0 * ((s - 900.0) / 1900.0).sin() * smoothstep(900.0, 2400.0, s);
        let half = HALF_M + (190.0 - HALF_M) * smoothstep(150.0, 1500.0, s);
        let beside = half - (t - mid(s)).abs();
        let past = s - self.lip(t);
        let pool = 2300.0 - (s - 8600.0).hypot(t - mid(8600.0));
        let gorge = if s < 8600.0 { (beside / 46.0).min(past / 9.0) } else { -1e9 };
        let deep = gorge.max(pool / 60.0);
        // The river above comes out of a lake too
        let sway = 420.0 * (s / 2600.0).sin() * smoothstep(-1500.0, -4000.0, s);
        let wide = HALF_M + 420.0 * smoothstep(-900.0, -5000.0, s);
        let shore = if s > 0.0 { s.hypot(((t).abs() - HALF_M).max(0.0)) } else if s > -8200.0 { (t - sway).abs() - wide } else { 1e9 };
        let shore = shore.min((s + 8200.0).hypot(t) - 2500.0).min(if deep > -1e3 { -deep * 46.0 } else { 1e9 });
        let isle = {
            let w = ISLE.1 * smoothstep(-620.0, -330.0, s).sqrt();
            smoothstep(w + 4.0, w - 14.0, (t - ISLE.0).abs()) * (w > 1.0) as i32 as f64
        };
        let rough = (0.20 * (h - self.h0)).clamp(-6.0, 90.0);
        let table = above - (DROP_M - 9.0) * smoothstep(4200.0, 7400.0, s) * smoothstep(5200.0, 2600.0, t.abs()).max(smoothstep(5000.0, 9000.0, s));
        let bank = 8.0 * smoothstep(0.0, 70.0, shore) + rough * smoothstep(60.0, 900.0, shore);
        let up = (table + bank).max(below + 2.0) + 6.0 * isle;
        let cut = if spacing > 800.0 { 0.0 } else { smoothstep(0.0, 1.0, deep) };
        let made = up + (below - up) * cut;
        let over = smoothstep(7.0, -7.0, shore) * (1.0 - isle) * (past < 0.0 && s < 0.0) as i32 as f64;
        let water = over.max(smoothstep(1.05, 1.2, deep) * smoothstep(12.0, 18.0, past));
        let rock = 0.0;
        Lie { h: h + (made - h) * hold, water: water * smoothstep(0.98, 1.0, hold), rock, hold }
    }

    /// The falling water as triangles: from the middle of the wonder at the height of the upper river, 9 numbers a
    /// corner: place, way outwards, then metres across, seconds fallen, and 0 for falling, up to 1 in the pool.
    pub fn curtain(&self) -> (Vec<f32>, Vec<u32>) {
        const STEP: f64 = 7.0;
        const ROWS: usize = 15;
        let zero = self.dir.scale(R_EARTH + self.h0);
        let (mut v, mut idx) = (Vec::new(), Vec::new());
        let n = (2.0 * HALF_M / STEP) as i32;
        let mut joined = false;
        for i in 0..=n {
            let t = -HALF_M + i as f64 * STEP;
            if !self.runs(t) {
                joined = false;
                continue;
            }
            let (s0, s1) = (self.lip(t - 12.0), self.lip(t + 12.0));
            // Outwards from the edge, downstream
            let l = (s1 - s0).hypot(24.0);
            let out = (24.0 / l, -(s1 - s0) / l);
            let o = self.along.scale(out.0).add(self.across.scale(out.1));
            let first = (v.len() / 9) as u32;
            for k in 0..ROWS {
                // Over the edge, down, and into the pool
                let fall = (2.0 * DROP_M / 9.81).sqrt();
                let (r, y, time, pool) = match k {
                    0 => (-26.0, 0.10, -0.8, 0.0),
                    1 => (-1.0, 0.35, -0.1, 0.0),
                    k if k < ROWS - 3 => {
                        let x = (k - 1) as f64 / (ROWS - 5) as f64;
                        let time = fall * x.min(1.0);
                        (1.0 + 4.6 * time, 0.35 - 4.905 * time * time, time, 0.0)
                    }
                    k => {
                        let x = (k - (ROWS - 4)) as f64 / 3.0;
                        (1.0 + 4.6 * fall + 60.0 * x, -DROP_M + 0.45, fall + x, 0.25 + 0.75 * x)
                    }
                };
                let p = self.at(self.lip(t) + r * out.0, t + r * out.1).scale(R_EARTH + self.h0 + y).sub(zero);
                v.extend([p.x, p.y, p.z, o.x, o.y, o.z, t, time, pool].map(|x| x as f32));
                if joined && k > 0 {
                    let (a, b) = (first + k as u32, first + k as u32 - ROWS as u32);
                    idx.extend([a - 1, a, b, a - 1, b, b - 1]);
                }
            }
            joined = true;
        }
        (v, idx)
    }

    /// Where clots of water break loose: `n` places along the edge, 8 numbers each: place as in `curtain`, a number of
    /// its own (0..1), way outwards, and another number.
    pub fn drops(&self, n: usize) -> Vec<f32> {
        let zero = self.dir.scale(R_EARTH + self.h0);
        let mut v = Vec::with_capacity(n * 8);
        for i in 0..n {
            let r = |k: f64| (i as f64 * k + 0.5).fract();
            let t = HALF_M * (2.0 * r(0.754_877_666_246_693) - 1.0);
            if !self.runs(t) {
                continue;
            }
            let ds = self.lip(t + 12.0) - self.lip(t - 12.0);
            let l = ds.hypot(24.0);
            let o = self.along.scale(24.0 / l).add(self.across.scale(-ds / l));
            let p = self.at(self.lip(t), t).scale(R_EARTH + self.h0).sub(zero);
            v.extend([p.x, p.y, p.z, r(0.569_840_290_998_053), o.x, o.y, o.z, r(0.381_966_011_250_105)].map(|x| x as f32));
        }
        v
    }

    /// Places in the pool where spray rises.
    pub fn spray(&self) -> impl Iterator<Item = DVec3> + '_ {
        (0..9).map(|i| -HALF_M * 0.9 + i as f64 * HALF_M * 0.225).filter(|t| self.runs(*t)).map(|t| self.at(self.lip(t) + 34.0, t * 0.97).scale(R_EARTH + self.below()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::{terrain_features, terrain_height};

    pub fn all() -> Vec<Wonder> {
        let n = (R_EARTH / CELL_M).ceil() as i32;
        let mut out = Vec::new();
        for x in -n..n {
            for y in -n..n {
                for z in -n..n {
                    out.extend(in_cell([x, y, z]));
                }
            }
        }
        out
    }

    fn ground(d: DVec3) -> f64 { terrain_height(d.x, d.y, d.z, 5.0) }
    fn wet(d: DVec3) -> f64 {
        terrain_features(d.x, d.y, d.z, ground(d), 0.01, terrain_moisture(d.x, d.y, d.z)).river
    }

    /// There are some of both, deep and high, with water where it belongs, and no edge where they end.
    #[test]
    fn wonders_stand_in_the_land() {
        let all = all();
        for k in [Kind::Canyon, Kind::Falls] {
            assert!(all.iter().filter(|w| w.kind == k).count() >= 4, "{k:?}");
        }
        for w in &all {
            match w.kind {
                Kind::Canyon => {
                    let (m, _) = w.bend(0.0);
                    let floor = ground(w.at(0.0, m));
                    let rim = [-1.3, 1.3].map(|x| ground(w.at(0.0, m + x * w.half_width(0.0))));
                    assert!(rim.iter().all(|r| r - floor > 500.0), "{rim:?} over {floor}");
                    assert!(wet(w.at(0.0, m)) > 0.9);
                    for i in -13..13 {
                        let s = i as f64 * 1000.0;
                        assert!((ground(w.at(s, w.bend(s).0)) - floor).abs() < 1.0, "the river lies level");
                    }
                }
                Kind::Falls => {
                    let t = -200.0;
                    let e = w.lip(t);
                    let (a, b) = (ground(w.at(e - 12.0, t)), ground(w.at(e + 14.0, t)));
                    assert!((a - w.h0).abs() < 1.5 && (b - w.below()).abs() < 1.5, "{a} over {b}, not {}", w.h0);
                    for (s, t) in [(e - 40.0, t), (e + 40.0, t), (-8200.0, 0.0), (-3000.0, 0.0)] {
                        assert!(wet(w.at(s, t)) > 0.9, "dry at {s} {t}");
                    }
                    let (v, idx) = w.curtain();
                    assert!(idx.iter().all(|i| (*i as usize) < v.len() / 9) && idx.len() > 5000);
                    let d = w.drops(400);
                    assert!(d.len() % 8 == 0 && d.len() > 300 * 8 && d.iter().all(|x| x.is_finite()));
                }
            }
            // From well outside inwards no step
            let mut last = None;
            for i in 0..5000 {
                let d = w.at(i as f64 * 5.0 + 9_000.0, 9_500.0);
                let y = ground(d) - crate::biome::raise(d, crate::terrain::base_height(d.x, d.y, d.z, 5.0), 5.0);
                assert!(last.is_none_or(|l: f64| (y - l).abs() < 9.0), "{:?} {i} {last:?} {y}", w.kind);
                last = Some(y);
            }
            assert!(crate::settlement::settlements_around(crate::tiles::sphere_dir_to_tile_key(w.dir, 11), 1).iter().all(|h| !keep_clear(h.dir)));
        }
    }
}
