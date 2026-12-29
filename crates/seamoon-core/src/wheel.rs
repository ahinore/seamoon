//! Wheels of cars, buses and lorries: a tyre with a tread, a rim with spokes, a brake behind it. They roll and steer
//! in the vertex shader (`roadWheel`), which knows them by their flag.

use crate::living_city::VoxelActorBuilder;
use crate::vehicle_body::{cross, dot, plate, sub, unit, V3};
use std::f32::consts::TAU;

/// Flag of a wheel: `ROLLING` + 0.02 for each place in `PLACES`.
const ROLLING: f32 = 30.0;

/// Height of the hub and place along the vehicle; the shader has the same list. Those with an even number steer.
/// 0, 1 saloon, 2, 3 estate car, 4, 5 bus, 6, 7, 9 lorry.
pub(crate) const PLACES: [(f32, f32); 10] = [
    (0.34, 1.32), (0.34, -1.32), (0.34, 1.32), (0.34, -1.32), (0.46, 1.72), (0.46, -2.85), (0.47, 2.75), (0.47, -1.85), (0.47, 0.0), (0.47, -3.05),
];

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Rim {
    /// Five pairs of spokes.
    Twin,
    /// Ten thin ones.
    Ten,
    /// Pressed steel with round holes; bulging, or hollow with two tyres side by side.
    Steel { hollow: bool },
}

const TYRE: V3 = [0.060, 0.061, 0.066];
const TREAD: V3 = [0.075, 0.076, 0.080];
const GROOVE: V3 = [0.022, 0.022, 0.025];
const DARK: V3 = [0.070, 0.072, 0.078];
const DISC: V3 = [0.42, 0.42, 0.43];

struct Round<'a> {
    b: &'a mut VoxelActorBuilder,
    /// Middle of the wheel, and which way its face looks.
    c: V3,
    out: f32,
    flag: f32,
}

impl Round<'_> {
    fn at(&self, a: f32, r: f32, d: f32) -> V3 {
        let (s, c) = a.sin_cos();
        [self.c[0] + self.out * d, self.c[1] + r * s, self.c[2] + r * c]
    }

    /// Turned body: `(radius, distance from the middle towards the face, colour of the band that begins here)`.
    fn lathe(&mut self, line: &[(f32, f32, V3)], n: usize, smooth: bool) {
        let slope = |k: usize| { let (a, c) = (line[k], line[k + 1]); let (dr, dd) = (c.0 - a.0, c.1 - a.1); let l = dr.hypot(dd).max(1e-6); (dd / l, -dr / l) };
        for k in 0..line.len() - 1 {
            let own = slope(k);
            let mean = |o: (f32, f32)| if smooth && own.0 * o.0 + own.1 * o.1 > 0.3 { let (x, y) = (own.0 + o.0, own.1 + o.1); let l = x.hypot(y); (x / l, y / l) } else { own };
            let (n0, n1) = (if k > 0 { mean(slope(k - 1)) } else { own }, if k + 2 < line.len() { mean(slope(k + 1)) } else { own });
            for i in 0..n {
                let (a0, a1) = (i as f32 / n as f32 * TAU, (i + 1) as f32 / n as f32 * TAU);
                let p = [self.at(a0, line[k].0, line[k].1), self.at(a1, line[k].0, line[k].1), self.at(a1, line[k + 1].0, line[k + 1].1), self.at(a0, line[k + 1].0, line[k + 1].1)];
                let nn = |a: f32, m: (f32, f32)| { let (s, c) = a.sin_cos(); [self.out * m.1, m.0 * s, m.0 * c] };
                self.b.push_smooth(p, [nn(a0, n0), nn(a1, n0), nn(a1, n1), nn(a0, n1)], line[k].2, self.flag);
            }
        }
    }

    /// Bar from the hub outwards at the angle `a`: `(radius, distance, half width)` of its ends and `deep` sides.
    fn spoke(&mut self, a: f32, ends: [(f32, f32, f32); 3], deep: f32, col: V3) {
        let p = |(r, d, w): (f32, f32, f32), s: f32, back: f32| {
            let t = a + s * (w / r).asin();
            self.at(t, r, d - back)
        };
        let mut faces = Vec::new();
        for e in ends.windows(2) {
            faces.push([p(e[0], -1.0, 0.0), p(e[0], 1.0, 0.0), p(e[1], 1.0, 0.0), p(e[1], -1.0, 0.0)]);
            for s in [-1.0f32, 1.0] {
                // A bevel, then the side
                let b = |q: (f32, f32, f32)| (q.0, q.1 - 0.008, q.2 + 0.006);
                faces.push([p(e[0], s, 0.0), p(b(e[0]), s, 0.0), p(b(e[1]), s, 0.0), p(e[1], s, 0.0)]);
                faces.push([p(b(e[0]), s, 0.0), p(b(e[0]), s, deep), p(b(e[1]), s, deep), p(b(e[1]), s, 0.0)]);
            }
        }
        let mid = self.at(a, 0.5 * (ends[0].0 + ends[2].0), ends[1].1 - deep);
        for f in faces {
            let n = unit(cross(sub(f[1], f[0]), sub(f[2], f[0])));
            let n = if dot(n, sub(f[0], mid)) < 0.0 { n.map(|x| -x) } else { n };
            self.b.push_smooth(f, [n; 4], col, self.flag);
        }
    }

    fn knob(&mut self, a: f32, ring: f32, d: f32, r: f32, high: f32, n: usize, col: V3) {
        let m = self.at(a, ring, d);
        let (flag, out) = (self.flag, self.out);
        let mut o = Round { b: &mut *self.b, c: m, out, flag };
        o.lathe(&[(r, 0.0, col), (r * 0.85, high, col), (0.0, high, col)], n, false);
    }
}

/// Wheel at `x`, at number `at` of `PLACES`; `half` its half width, `out` the side its face looks to.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wheel(b: &mut VoxelActorBuilder, x: f32, at: usize, r: f32, rim: f32, half: f32, out: f32, style: Rim, metal: V3) {
    let (y, z) = PLACES[at];
    wheel_with(b, [x, y, z], ROLLING + 0.02 * at as f32, r, rim, half, out, style, metal);
}

/// The same anywhere and with any flag.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wheel_with(b: &mut VoxelActorBuilder, c: V3, flag: f32, r: f32, rim: f32, half: f32, out: f32, style: Rim, metal: V3) {
    let h = half;
    let mut w = Round { b, c, out, flag };
    let n = 30;
    let twin = matches!(style, Rim::Steel { hollow: true });
    // From the back over the tread to the face
    let one = |mid: f32, h: f32| [
        (rim, mid - h * 0.74, TYRE), (rim + (r - rim) * 0.30, mid - h * 0.97, TYRE), (rim + (r - rim) * 0.62, mid - h, TYRE), (r * 0.968, mid - h * 0.90, TYRE),
        (r * 0.993, mid - h * 0.76, TREAD), (r, mid - h * 0.36, GROOVE), (r, mid - h * 0.27, TREAD), (r, mid + h * 0.27, GROOVE), (r, mid + h * 0.36, TREAD),
        (r * 0.993, mid + h * 0.76, TYRE), (r * 0.968, mid + h * 0.90, TYRE), (rim + (r - rim) * 0.62, mid + h, TYRE), (rim + (r - rim) * 0.30, mid + h * 0.97, TYRE), (rim, mid + h * 0.74, TYRE),
    ];
    if twin {
        w.lathe(&one(-h * 0.53, h * 0.47), n, true);
        w.lathe(&one(h * 0.53, h * 0.47), n, true);
    } else {
        w.lathe(&one(0.0, h), n, true);
    }
    let face = h * if twin { 0.88 } else { 0.80 };
    let lip = metal.map(|v| (v * 1.12).min(0.9));
    let back = metal.map(|v| v * 0.45);
    match style {
        Rim::Twin | Rim::Ten => {
            w.lathe(&[(rim * 1.03, face - 0.010, lip), (rim * 1.02, face + 0.006, lip), (rim * 0.955, face + 0.004, lip), (rim * 0.93, face - 0.018, back), (rim * 0.88, -h * 0.35, back), (rim * 0.86, -h * 0.72, DARK), (0.0, -h * 0.72, DARK)], n, true);
            // Brake: disc and what grips it
            w.lathe(&[(rim * 0.74, -h * 0.05, DISC), (rim * 0.74, h * 0.06, DISC), (rim * 0.40, h * 0.06, DARK), (rim * 0.36, h * 0.20, DARK), (0.0, h * 0.20, DARK)], 20, false);
            let (count, wide, spread) = if style == Rim::Twin { (5, 0.115, 0.17) } else { (10, 0.075, 0.0) };
            for k in 0..count {
                let a = k as f32 / count as f32 * TAU + 0.3;
                for s in if spread > 0.0 { [-1.0f32, 1.0].as_slice() } else { &[0.0] } {
                    let line = [(rim * 0.24, face - 0.010, rim * wide), (rim * 0.60, face - 0.004, rim * wide * 0.80), (rim * 0.95, face - 0.012, rim * wide * 0.78)];
                    w.spoke(a + s * spread, line, 0.040, metal);
                }
            }
            w.lathe(&[(rim * 0.31, face - 0.045, metal), (rim * 0.30, face - 0.010, metal), (rim * 0.17, face - 0.004, DARK), (rim * 0.155, face + 0.002, DARK), (0.0, face + 0.005, DARK)], 20, false);
            for k in 0..5 {
                w.knob((k as f32 + 0.5) / 5.0 * TAU + 0.3, rim * 0.235, face - 0.010, 0.008, 0.007, 6, DARK);
            }
        }
        Rim::Steel { hollow } => {
            let deep = if hollow { -h * 0.10 } else { face - 0.02 };
            let (cone, hub) = if hollow { (deep + 0.03, deep + 0.14) } else { (face + 0.015, face + 0.055) };
            w.lathe(&[(rim * 1.03, face - 0.012, lip), (rim * 1.02, face + 0.008, lip), (rim * 0.95, face + 0.006, lip), (rim * 0.92, face - 0.02, back), (rim * 0.90, deep - 0.02, metal), (rim * 0.60, cone, metal), (rim * 0.40, cone + 0.012, DARK), (rim * 0.37, cone + 0.012, metal), (rim * 0.34, hub, metal), (rim * 0.27, hub + 0.015, metal), (0.0, hub + 0.017, metal)], n, false);
            for k in 0..8 {
                // Holes, dark and a little sunk
                let a = k as f32 / 8.0 * TAU;
                let (r0, d0) = (rim * 0.755, 0.5 * (deep - 0.02 + cone) + 0.004);
                let slope = (cone - deep + 0.02) / (rim * 0.30);
                let hole: Vec<V3> = (0..12).map(|i| {
                    let t = i as f32 / 12.0 * TAU;
                    let (u, v) = (0.030 * t.cos() * rim / 0.29, 0.024 * t.sin() * rim / 0.29);
                    w.at(a + u / r0, r0 + v, d0 - v * slope)
                }).collect();
                plate(w.b, &hole, [w.out, 0.0, 0.0], [0.03, 0.03, 0.034], w.flag);
            }
            for k in 0..10 {
                w.knob(k as f32 / 10.0 * TAU, rim * 0.50, cone + 0.006, 0.013, 0.022, 6, metal.map(|v| v * 0.8));
            }
        }
    }
}

/// How far the wheels have turned and to which side they point, for the shader: below zero, as a door that is open
/// is above. `rolled` in metres, `steer` in radians to the right.
pub(crate) fn rolling(rolled: f64, r: f64, steer: f64) -> f32 {
    let turns = (rolled / (std::f64::consts::TAU * r)).rem_euclid(1.0).min(0.998);
    -((steer / 0.6 * 31.0).round().clamp(-31.0, 31.0) + 32.0 + turns) as f32
}
