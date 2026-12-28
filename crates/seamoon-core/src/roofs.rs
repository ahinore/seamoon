//! Sloped roofs of houses, shops and works: one shape for the buildings close by and for those farther off.

use std::sync::atomic::{AtomicBool, Ordering};

static STEPPED: AtomicBool = AtomicBool::new(false);

/// Leave the stepped roofs of before (`?town=old`).
pub fn keep_stepped() { STEPPED.store(true, Ordering::Relaxed) }
pub fn sloped() -> bool { !STEPPED.load(Ordering::Relaxed) }

pub type P3 = [f64; 3];

/// Four corners in order (the last two may be one), the slope at each, and the material.
pub struct Face {
    pub p: [P3; 4],
    pub n: [P3; 4],
    pub mat: f32,
}

impl Face {
    /// Its two triangles, seen from the side it looks to.
    pub fn order(&self) -> [usize; 6] {
        let (p, n) = (&self.p, &self.n);
        let sub = |a: P3, b: P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let (a, b) = (sub(p[2], p[0]), sub(p[3], p[1]));
        let f = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let m: P3 = std::array::from_fn(|i| n[0][i] + n[1][i] + n[2][i] + n[3][i]);
        if f[0] * m[0] + f[1] * m[1] + f[2] * m[2] >= 0.0 { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] }
    }
}

const WALL: f32 = 1.0;
const TRIM: f32 = 2.0;
const ROOF: f32 = 4.0;
const PAINT: f32 = 5.0;
const METAL: f32 = 6.0;

/// Where a roof goes: half width and depth over the eaves, the same of the walls below, its foot and its top.
#[derive(Clone, Copy)]
pub struct Seat {
    pub eave: [f64; 2],
    pub wall: [f64; 2],
    pub y0: f64,
    pub y1: f64,
}

#[derive(Default)]
pub struct Roof(pub Vec<Face>);

impl Roof {
    /// A flat face that looks towards `out`.
    fn flat(&mut self, p: [P3; 4], out: P3, mat: f32) {
        let sub = |a: P3, b: P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let (a, b) = (sub(p[2], p[0]), sub(p[3], p[1]));
        let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l < 1e-9 {
            return;
        }
        let s = if n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0.0 { -1.0 / l } else { 1.0 / l };
        self.0.push(Face { p, n: [n.map(|x| x * s); 4], mat });
    }

    /// Sides of a box and, for `caps`, its bottom and top.
    fn block(&mut self, a: P3, b: P3, mat: f32, caps: bool) {
        for s in [-1.0, 1.0] {
            let (x, z) = if s > 0.0 { (b[0], b[2]) } else { (a[0], a[2]) };
            self.flat([[x, a[1], a[2]], [x, a[1], b[2]], [x, b[1], b[2]], [x, b[1], a[2]]], [s, 0.0, 0.0], mat);
            self.flat([[a[0], a[1], z], [b[0], a[1], z], [b[0], b[1], z], [a[0], b[1], z]], [0.0, 0.0, s], mat);
            let y = if s > 0.0 { b[1] } else { a[1] };
            if caps {
                self.flat([[a[0], y, a[2]], [b[0], y, a[2]], [b[0], y, b[2]], [a[0], y, b[2]]], [0.0, s, 0.0], mat);
            }
        }
    }

    /// Underside and edge of the eaves.
    fn eaves(&mut self, s: &Seat, y: f64, thick: f64) {
        let ([a, b], [c, d]) = (s.eave, s.wall);
        for m in [-1.0, 1.0] {
            self.flat([[-a, y, m * b], [a, y, m * b], [a, y + thick, m * b], [-a, y + thick, m * b]], [0.0, 0.0, m], TRIM);
            self.flat([[m * a, y, -b], [m * a, y, b], [m * a, y + thick, b], [m * a, y + thick, -b]], [m, 0.0, 0.0], TRIM);
            self.flat([[-a, y, m * b], [a, y, m * b], [c, y, m * d * 0.98], [-c, y, m * d * 0.98]], [0.0, -1.0, 0.0], TRIM);
            self.flat([[m * a, y, -b], [m * a, y, b], [m * c * 0.98, y, d], [m * c * 0.98, y, -d]], [0.0, -1.0, 0.0], TRIM);
        }
    }

    /// Four slopes up to a rectangle or ridge of half size `top`.
    fn hip(&mut self, foot: [f64; 2], top: [f64; 2], y0: f64, y1: f64) {
        for m in [-1.0, 1.0] {
            self.flat([[-foot[0], y0, m * foot[1]], [foot[0], y0, m * foot[1]], [top[0], y1, m * top[1]], [-top[0], y1, m * top[1]]], [0.0, 1.0, m], ROOF);
            self.flat([[m * foot[0], y0, -foot[1]], [m * foot[0], y0, foot[1]], [m * top[0], y1, top[1]], [m * top[0], y1, -top[1]]], [m, 1.0, 0.0], ROOF);
        }
    }

    /// Two slopes with the ridge along `x`, boards at their ends and gables at `wall` from the middle.
    fn gable(&mut self, half: f64, wall: f64, depth: f64, wall_depth: f64, y0: f64, y1: f64, thick: f64) {
        for m in [-1.0, 1.0] {
            self.flat([[-half, y0, m * depth], [half, y0, m * depth], [half, y1, 0.0], [-half, y1, 0.0]], [0.0, 1.0, m], ROOF);
            self.flat([[-half, y0 - thick, m * depth], [half, y0 - thick, m * depth], [half, y1 - thick, 0.0], [-half, y1 - thick, 0.0]], [0.0, -1.0, -m], TRIM);
            self.flat([[-half, y0 - thick, m * depth], [half, y0 - thick, m * depth], [half, y0, m * depth], [-half, y0, m * depth]], [0.0, 0.0, m], TRIM);
            for s in [-1.0, 1.0] {
                let x = s * half;
                self.flat([[x, y0 - thick * 1.4, m * depth], [x, y1 - thick * 1.4, 0.0], [x, y1, 0.0], [x, y0, m * depth]], [s, 0.0, 0.0], TRIM);
            }
        }
        // The wall goes up under the slopes
        let at = |z: f64| y1 - (y1 - y0) * z / depth - thick * 0.5;
        for s in [-1.0, 1.0] {
            let x = s * wall;
            for m in [-1.0, 1.0] {
                self.flat([[x, y0 - thick * 2.0, 0.0], [x, y0 - thick * 2.0, m * wall_depth], [x, at(wall_depth).max(y0 - thick * 2.0), m * wall_depth], [x, at(0.0), 0.0]], [s, 0.0, 0.0], WALL);
            }
        }
    }

    /// Something round: outline of `(radius, height, material)` from the bottom up.
    pub fn round(&mut self, cx: f64, cz: f64, sides: usize, line: &[(f64, f64, f32)]) {
        for w in line.windows(2) {
            let ((r0, y0, _), (r1, y1, mat)) = (w[0], w[1]);
            let (nr, ny) = (y1 - y0, r0 - r1);
            let l = (nr * nr + ny * ny).sqrt().max(1e-9);
            for k in 0..sides {
                let [a, b] = [k, k + 1].map(|k| (k as f64 * std::f64::consts::TAU / sides as f64).sin_cos());
                let at = |r: f64, y: f64, (s, c): (f64, f64)| [cx + r * c, y, cz + r * s];
                let n = |(s, c): (f64, f64)| [nr / l * c, ny / l, nr / l * s];
                self.0.push(Face { p: [at(r0, y0, a), at(r0, y0, b), at(r1, y1, b), at(r1, y1, a)], n: [n(a), n(b), n(b), n(a)], mat });
            }
        }
    }

    fn chimney(&mut self, x: f64, z: f64, r: f64, y0: f64, y1: f64) {
        let cap = (y1 - y0) * 0.10;
        self.block([x - r, y0, z - r], [x + r, y1 - cap, z + r], TRIM, false);
        self.block([x - r * 1.22, y1 - cap, z - r * 1.22], [x + r * 1.22, y1 - cap * 0.4, z + r * 1.22], TRIM, true);
        self.block([x - r * 0.45, y1 - cap * 0.4, z - r * 0.45], [x + r * 0.45, y1, z + r * 0.45], TRIM, true);
    }
}

/// The roof of archetype `arch`, if it has a sloped one. `metre`: length of a metre across.
pub fn roof(arch: usize, s: &Seat, metre: f64) -> Option<Roof> {
    let mut o = Roof::default();
    let ([a, b], h) = (s.eave, s.y1 - s.y0);
    let thick = h * 0.06;
    let ridge = s.y1 - h * 0.08;
    match arch {
        3 => {
            o.eaves(s, s.y0, thick);
            // A break in the slope: flatter towards the eaves
            let y = s.y0 + thick;
            let (k, m) = (0.70, y + (ridge - y) * 0.36);
            o.hip([a, b], [a * k, b * k], y, m);
            o.hip([a * k, b * k], [a * 0.34, 0.0], m, ridge);
            o.block([-a * 0.36, ridge - thick * 0.6, -0.14 * metre], [a * 0.36, ridge + thick * 0.5, 0.14 * metre], TRIM, true);
            o.chimney(a * 0.44, -b * 0.24, 0.42 * metre, s.y0 + h * 0.4, s.y1);
        }
        5 => {
            o.gable(a, s.wall[0], b, s.wall[1], s.y0 + thick, ridge, thick);
            o.block([-a, ridge - thick * 0.5, -0.12 * metre], [a, ridge + thick * 0.4, 0.12 * metre], TRIM, true);
            // A dormer to the street
            let (w, z) = (0.85 * metre, b * 0.56);
            let on = |z: f64| s.y0 + thick + (ridge - s.y0 - thick) * (1.0 - z / b);
            let (y0, y1) = (on(z), on(z) + h * 0.30);
            let back = (b * (1.0 - (y1 - s.y0 - thick) / (ridge - s.y0 - thick))).max(0.0);
            o.flat([[-w, y0 - thick, z], [w, y0 - thick, z], [w, y1, z], [-w, y1, z]], [0.0, 0.0, 1.0], WALL);
            o.flat([[-w * 0.68, y0 + h * 0.05, z + 0.03 * metre], [w * 0.68, y0 + h * 0.05, z + 0.03 * metre], [w * 0.68, y1 - h * 0.03, z + 0.03 * metre], [-w * 0.68, y1 - h * 0.03, z + 0.03 * metre]], [0.0, 0.0, 1.0], 3.25);
            let peak = (y1 + h * 0.14).min(ridge - thick);
            o.flat([[-w, y1, z], [w, y1, z], [0.0, peak, z], [0.0, peak, z]], [0.0, 0.0, 1.0], WALL);
            for m in [-1.0, 1.0] {
                o.flat([[m * w, y0 - thick, z], [m * w, y1, z], [m * w, y1, back], [m * w, y1, back]], [m, 0.0, 0.0], WALL);
                o.flat([[m * w * 1.25, y1 - h * 0.03, z + 0.2 * metre], [0.0, peak + h * 0.01, z + 0.2 * metre], [0.0, peak + h * 0.01, 0.0], [m * w * 1.25, y1 - h * 0.03, back * 0.8]], [m, 1.0, 0.0], ROOF);
            }
            o.chimney(a * 0.50, -b * 0.30, 0.42 * metre, s.y0 + h * 0.3, s.y1);
        }
        8 => {
            // Hipped below, gabled above
            o.eaves(s, s.y0, thick);
            let (y, m) = (s.y0 + thick, s.y0 + h * 0.40);
            let (c, d) = (a * 0.60, b * 0.52);
            o.hip([a, b], [a * 0.78, b * 0.75], y, y + (m - y) * 0.42);
            o.hip([a * 0.78, b * 0.75], [c * 0.92, d * 0.96], y + (m - y) * 0.42, m);
            o.gable(c, c * 0.88, d, d * 0.94, m, ridge, thick * 0.8);
            o.block([-c * 1.03, ridge - thick * 0.6, -0.15 * metre], [c * 1.03, s.y1 - thick * 0.4, 0.15 * metre], TRIM, true);
            for m in [-1.0, 1.0] {
                o.block([m * c * 1.03 - 0.16 * metre, ridge, -0.17 * metre], [m * c * 1.03 + 0.16 * metre, s.y1, 0.17 * metre], TRIM, true);
            }
        }
        9 => {
            // Saw teeth with their glass to one side
            let (y0, y1, w) = (s.y0, s.y0 + h * 0.52, 2.0 * a / 3.0);
            for k in 0..3 {
                let (x0, x1) = (-a + w * k as f64, -a + w * (k + 1) as f64);
                let low = y0 + (y1 - y0) * 0.10;
                o.flat([[x0, y1, -b], [x0, y1, b], [x1, low, b], [x1, low, -b]], [0.3, 1.0, 0.0], ROOF);
                o.flat([[x0, y0, -b], [x0, y0, b], [x0, y1, b], [x0, y1, -b]], [-1.0, 0.0, 0.0], WALL);
                let (g0, g1, x) = (y0 + (y1 - y0) * 0.26, y1 - (y1 - y0) * 0.08, x0 - 0.03 * metre);
                o.flat([[x, g0, -b * 0.94], [x, g0, b * 0.94], [x, g1, b * 0.94], [x, g1, -b * 0.94]], [-1.0, 0.0, 0.0], 3.25);
                for m in [-1.0, 1.0] {
                    o.flat([[x0, y0, m * b], [x1, y0, m * b], [x1, low, m * b], [x0, y1, m * b]], [0.0, 0.0, m], WALL);
                    let e = 0.10 * metre;
                    o.flat([[x0, y1 - e * 0.4, m * (b + e)], [x1, low - e * 0.4, m * (b + e)], [x1, low, m * (b + e)], [x0, y1 + e * 0.2, m * (b + e)]], [0.0, 0.0, m], TRIM);
                }
                o.block([x0 - 0.12 * metre, y1 - h * 0.012, -b - 0.12 * metre], [x0 + 0.12 * metre, y1 + h * 0.012, b + 0.12 * metre], TRIM, true);
            }
            let (x, z, r) = (a - 1.7 * metre, -b + 1.7 * metre, 0.95 * metre);
            let t = |u: f64| (r * (1.0 - 0.28 * u), s.y0 + h * u);
            let ((r0, h0), (r1, h1), (r2, h2), (r3, h3)) = (t(0.0), t(0.74), t(0.86), t(1.0));
            o.round(x, z, 14, &[(r0, h0, TRIM), (r1, h1, TRIM), (r2, h2, PAINT), (r3 * 1.10, h2, PAINT), (r3 * 1.10, h3, PAINT), (r3 * 0.8, h3, METAL), (0.0, h3 - h * 0.02, METAL)]);
        }
        10 => {
            let y = s.y0 + thick;
            o.gable(a, s.wall[0], b, s.wall[1], y, s.y1 - h * 0.22, thick);
            // Lantern along the ridge
            let top = s.y1 - h * 0.10;
            o.block([-a * 0.80, s.y1 - h * 0.45, -b * 0.08], [a * 0.80, top, b * 0.08], 3.25, false);
            for m in [-1.0, 1.0] {
                o.flat([[-a * 0.82, top - h * 0.03, m * b * 0.12], [a * 0.82, top - h * 0.03, m * b * 0.12], [a * 0.82, s.y1, 0.0], [-a * 0.82, s.y1, 0.0]], [0.0, 1.0, m], ROOF);
                for x in [-0.45, 0.10, 0.55] {
                    let z = m * b * 0.52;
                    let foot = y + (s.y1 - h * 0.22 - y) * 0.40;
                    o.round(a * x, z, 10, &[(0.35 * metre, foot, METAL), (0.35 * metre, foot + h * 0.30, METAL), (0.55 * metre, foot + h * 0.32, METAL), (0.0, foot + h * 0.46, METAL)]);
                }
            }
        }
        11 => {
            let top = s.y0 + h * 0.80;
            for m in [-1.0, 1.0] {
                let (x, z, r) = (m * a * 0.44, -b * 0.28, a * 0.28);
                let mut line = vec![(r, s.y0, METAL)];
                for k in 1..=4 {
                    let y = s.y0 + (top - s.y0) * k as f64 / 4.0;
                    line.extend([(r, y - h * 0.02, METAL), (r * 1.03, y - h * 0.015, METAL), (r * 1.03, y, METAL), (r, y, METAL)]);
                }
                line.extend([(r * 1.04, top, METAL), (r * 0.24, s.y1 - h * 0.05, ROOF), (r * 0.24, s.y1, METAL), (0.0, s.y1, METAL)]);
                o.round(x, z, 18, &line);
            }
            o.block([-a * 0.44, top - h * 0.12, -b * 0.28 - 0.4 * metre], [a * 0.44, top - h * 0.05, -b * 0.28 + 0.4 * metre], PAINT, true);
        }
        _ => return None,
    }
    Some(o)
}
