//! The station driven through an asteroid: a rock with craters, cracks and boulders, a lined gate at either end of the
//! tunnel, and hamlets that stand upright on whatever ground they have.

use crate::habitat_shapes::soft;
use crate::landmarks::LmBuilder;
use crate::math::DVec3;
use crate::moon_shapes::{array, mast, push_facing, shelter, tanks, NONE};
use crate::monuments::lathe;
use crate::noise::{fbm3, hash3a, ridged3};
use crate::structures::{mat, BAY_H};
use crate::works::{tube, turned};
use std::f64::consts::{PI, TAU};

type Rgb = [f32; 3];
type P = [f64; 3];

const PALE: Rgb = [0.62, 0.64, 0.68];
const STEEL: Rgb = [0.42, 0.45, 0.50];
const CONCRETE: Rgb = [0.40, 0.39, 0.37];
const WARM: Rgb = [1.0, 0.72, 0.38];
const YELLOW: Rgb = [0.78, 0.55, 0.08];
/// Radius of the rock's own hole, and the half axes of the lined gate in it.
const HOLE: f64 = 106.0;
const GATE: (f64, f64) = (70.0, 52.0);

/// Shape of one rock.
pub(crate) struct Rock {
    seed: i32,
    half: f64,
    big: f64,
    squash: f64,
    /// Where they are on the unit ball, how wide (radians) and how deep.
    craters: Vec<(DVec3, f64, f64)>,
}

impl Rock {
    pub(crate) fn new(seed: i32, half: f64) -> Self {
        let h = |i: i32, k: i32| hash3a(i, k, 331, seed);
        let craters = (0..46).map(|i| {
            let (a, y) = (h(i, 0) * TAU, h(i, 1) * 1.7 - 0.85);
            let r = (1.0 - y * y).sqrt();
            let wide = 0.055 + 0.34 * h(i, 2).powi(4) + if i < 3 { 0.16 } else { 0.0 };
            (DVec3::new(r * a.sin(), r * a.cos(), y), wide, wide * (0.30 + 0.20 * h(i, 3)))
        }).collect();
        Rock { seed, half, big: 330.0 + 230.0 * crate::noise::hash3a(80, 0, 17, seed), squash: 0.68 + 0.26 * h(80, 1), craters }
    }

    /// Point of the surface: `a` around the tunnel, `t` along it from -1 to 1.
    fn at(&self, a: f64, t: f64) -> P {
        let (s, c) = a.sin_cos();
        // The plain body first, and which way is out of it
        let body = |t: f64| (1.0 - t.abs().powf(2.3)).max(0.0).sqrt();
        let wide = |t: f64| HOLE + (self.big - HOLE) * body(t) * 0.92;
        let (q, e) = (wide(t), 0.05);
        let slope = (wide((t + e).min(1.0)) - wide((t - e).max(-1.0))) / (((t + e).min(1.0) - (t - e).max(-1.0)) * self.half);
        let k = 1.0 / slope.hypot(1.0);
        // Partly away from the middle: straight out the ground would fold over itself at the shoulders
        let far = q.hypot(t * self.half * 0.8);
        let (out, ahead) = (0.42 * k + 0.58 * q / far, -0.42 * slope * k + 0.58 * t * self.half * 0.8 / far);
        let d = DVec3::new(q * s, q * c, t * self.half * 1.1).scale(1.0 / 330.0);
        let u = d.normalize();
        let f = |k: f64, o: i32, n: i32| fbm3(d.x * k, d.y * k, d.z * k, self.seed + o, n);
        let mut n = f(1.4, 0, 3) + 0.24 * ridged3(d.x * 2.3, d.y * 2.3, d.z * 2.3, self.seed + 5, 3) - 0.12;
        // Faces broken off flat, cracks, and rubble
        n += 0.07 * (f(4.0, 3, 2) * 6.0).tanh() - 0.09 * (1.0 - (f(3.1, 21, 2).abs() * 14.0).min(1.0)).powi(2) + 0.12 * f(9.0, 7, 5);
        let mut dig = 0.0;
        for (p, wide, deep) in &self.craters {
            let x = u.sub(*p).len() / wide;
            if x < 2.0 {
                let bowl = if x < 1.0 { (x * x - 1.0) * (1.0 - 0.12 * (x * 9.0).cos()) } else { 0.0 };
                dig += deep * (bowl + 0.26 * (-((x - 1.0) / if x < 1.0 { 0.12 } else { 0.32 }).powi(2)).exp());
            }
        }
        let calm = (body(t) / 0.42).min(1.0);
        let h = ((self.big - HOLE) * 0.80 * n.clamp(-0.55, 0.7) + 330.0 * 0.8 * dig) * calm * calm * (3.0 - 2.0 * calm);
        let q = (q + h * out).max(HOLE);
        [q * s, BAY_H * 0.5 - q * c * (1.0 + (self.squash - 1.0) * body(t)), t * self.half + h * ahead]
    }

    /// Outward normal there, over `e` radians.
    fn normal(&self, a: f64, t: f64, e: f64) -> DVec3 {
        let v = |p: P| DVec3::new(p[0], p[1], p[2]);
        let (x, y) = (v(self.at(a + e, t)).sub(v(self.at(a - e, t))), v(self.at(a, (t + e * 0.5).min(1.0))).sub(v(self.at(a, (t - e * 0.5).max(-1.0)))));
        x.cross(y).normalize()
    }

    /// Builds with `+y` out of the ground at `(a, t)`.
    fn stand(&self, b: &mut LmBuilder, a: f64, t: f64, turn: f64, make: impl FnOnce(&mut LmBuilder)) {
        let (p, n) = (self.at(a, t), self.normal(a, t, 0.05));
        turned(b, p, n.x.atan2(n.z), n.y.clamp(-1.0, 1.0).acos(), |b| turned(b, [0.0; 3], turn, 0.0, make));
    }
}

fn vertex(b: &mut LmBuilder, p: P, n: DVec3, col: Rgb, m: f32) {
    let p = b.pt(p[0], p[1], p[2]);
    let n = b.right.scale(n.x).add(b.up.scale(n.y)).add(b.fwd.scale(n.z)).normalize();
    b.verts.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32, col[0], col[1], col[2], m]);
}

/// Round house on the rock, `h` high: a shaft with bands of windows between posts.
fn tower(b: &mut LmBuilder, x: f64, z: f64, r: f64, h: f64, col: Rgb, lit: Rgb) {
    lathe(b, (x, z), &[(-14.0, r * 1.5), (0.6, r * 1.4), (1.2, r)], 16, NONE, CONCRETE, mat::PAINT);
    let n = (h / 4.0) as i32;
    for i in 0..n {
        let y = 1.2 + 4.0 * i as f64;
        lathe(b, (x, z), &[(y, r), (y + 1.5, r)], 16, NONE, col, mat::PAINT);
        let on = hash3a(i, (x * 7.0) as i32, (z * 7.0) as i32, 77) < 0.62;
        lathe(b, (x, z), &[(y + 1.5, r - 0.25), (y + 3.3, r - 0.25)], 16, NONE, if on { lit.map(|c| c * 0.55) } else { [0.03, 0.04, 0.06] }, if on { mat::GLOW } else { mat::GLASS_PLAIN });
        lathe(b, (x, z), &[(y + 1.5, r), (y + 1.5, r - 0.25)], 16, NONE, STEEL, mat::PAINT);
        lathe(b, (x, z), &[(y + 3.3, r - 0.25), (y + 3.3, r), (y + 4.0, r)], 16, NONE, col, mat::PAINT);
    }
    let y = 1.2 + 4.0 * n as f64;
    for k in 0..10 {
        let (s, c) = (k as f64 / 10.0 * TAU).sin_cos();
        b.add_strut([x + r * s, 0.8, z + r * c], [x + r * s, y, z + r * c], 0.16, STEEL, mat::PAINT);
    }
    lathe(b, (x, z), &[(y, r), (y + 0.2, r + 0.35), (y + 0.9, r + 0.35), (y + 1.0, r - 0.2), (y + 0.7, r - 0.5), (y + 0.7, 0.05)], 16, NONE, PALE, mat::PAINT);
    lathe(b, (x + r * 0.3, z), &[(y + 0.7, r * 0.3), (y + 2.6, r * 0.3), (y + 2.9, r * 0.2), (y + 2.95, 0.05)], 12, NONE, STEEL, mat::PAINT);
}

/// Garden under glass.
fn garden(b: &mut LmBuilder, x: f64, z: f64, r: f64, salt: i32) {
    lathe(b, (x, z), &[(-14.0, r * 1.15), (0.8, r * 1.1), (2.4, r * 1.03), (2.6, r)], 36, NONE, CONCRETE, mat::PAINT);
    lathe(b, (x, z), &[(1.9, r * 0.99), (1.9, 0.05)], 24, NONE, [0.10, 0.22, 0.07], mat::ROCK);
    let line: Vec<(f64, f64)> = (0..=8).map(|i| { let e = i as f64 / 8.0 * 0.5 * PI; (2.5 + r * 0.72 * e.sin(), (r * e.cos()).max(0.05)) }).collect();
    lathe(b, (x, z), &line, 36, NONE, [0.45, 0.75, 0.95], mat::GLASS_PLAIN);
    for k in 0..12 {
        let (s, c) = (k as f64 / 12.0 * TAU).sin_cos();
        for w in line.windows(2) { tube(b, [x + w[0].1 * s, w[0].0, z + w[0].1 * c], [x + w[1].1 * s, w[1].0, z + w[1].1 * c], 0.22, 5, PALE, mat::PAINT); }
    }
    for k in 0..4 {
        let h = |i: i32| hash3a(salt, k, i, 79);
        let (a, d) = (h(0) * TAU, r * 0.75 * h(1).sqrt());
        crate::habitat_shapes::tree(b, x + d * a.sin(), 1.9, z + d * a.cos(), 3.0 + 4.0 * h(2), 1.3 + 1.2 * h(3), h(4) < 0.3, false, [0.08, 0.24, 0.06], mat::LEAF);
    }
    lathe(b, (x, z), &[(2.0, 0.5), (6.0, 0.35), (6.1, 1.0), (6.5, 0.9), (6.6, 0.05)], 10, NONE, [1.0, 0.90, 0.70], mat::GLOW);
}

/// Covered way between two houses.
fn way(b: &mut LmBuilder, p: (f64, f64), q: (f64, f64)) {
    tube(b, [p.0, 1.6, p.1], [q.0, 1.6, q.1], 2.0, 12, PALE, mat::PAINT);
    let l = (q.0 - p.0).hypot(q.1 - p.1);
    let n = (l / 5.0).ceil() as i32;
    for i in 0..n {
        let k = (i as f64 + 0.5) / n as f64;
        let (x, z) = (p.0 + (q.0 - p.0) * k, p.1 + (q.1 - p.1) * k);
        b.add_strut([x, -8.0, z], [x, 1.0, z], 0.5, STEEL, mat::PAINT);
        b.add_strut([x, 3.55, z], [x, 3.75, z], 0.35, WARM, mat::GLOW);
    }
}

/// The lined gate: concrete with ribs, warning stripes, lamps, and homes with balconies dug in around it.
fn gate(b: &mut LmBuilder, z: f64, s: f64, hull: Rgb, neon: Rgb, rock: Rgb, seed: i32) {
    let yc = BAY_H * 0.5;
    const N: u32 = 96;
    // Along the outline from the tunnel to the rock: how far out (0 gate, 1 hole), how far forward
    let line = [(0.0, -30.0), (0.0, 13.0), (0.05, 15.0), (0.16, 15.0), (0.19, 13.0), (0.19, 3.0), (0.24, 1.0), (1.02, 0.0)];
    let at = |i: u32, (w, d): (f64, f64)| {
        let a = i as f64 / N as f64 * TAU;
        let (x, y) = (GATE.0 + (HOLE - GATE.0) * w, GATE.1 + (HOLE - GATE.1) * w);
        [x * a.sin(), yc - y * a.cos(), z + s * d]
    };
    for (k, w) in line.windows(2).enumerate() {
        let base = (b.verts.len() / 10) as u32;
        let (dw, dz) = ((w[1].0 - w[0].0) * 45.0, w[1].1 - w[0].1);
        let l = f64::hypot(dw, dz);
        for i in 0..=N {
            let (sn, c) = (i as f64 / N as f64 * TAU).sin_cos();
            // On the left hand going outwards along the line: into the open
            let (o, f) = (-dz / l, dw / l);
            let (o, f) = if k >= 4 && dz < 0.0 { (o.abs(), f) } else { (o, f) };
            let n = DVec3::new(sn * o, -c * o, s * f);
            for p in w { vertex(b, at(i, *p), n, [0.0; 3], 0.0); }
        }
        for i in 0..N {
            let stripe = k == 2 && (i / 3) % 2 == 0;
            let (col, m) = match k { 6 => (rock, mat::ROCK), 2 => (if stripe { YELLOW } else { [0.06, 0.06, 0.07] }, mat::PAINT), 0 => (hull, mat::PAINT), _ => (CONCRETE, mat::PAINT) };
            let v = base + 2 * i;
            // Each side has its colour at its own corners
            let own = (b.verts.len() / 10) as u32;
            for j in [v, v + 1, v + 3, v + 2] {
                let mut q: [f32; 10] = std::array::from_fn(|c| b.verts[j as usize * 10 + c]);
                (q[6], q[7], q[8], q[9]) = (col[0], col[1], col[2], m);
                b.verts.extend_from_slice(&q);
            }
            push_facing(b, [own, own + 1, own + 2]);
            push_facing(b, [own, own + 2, own + 3]);
        }
    }
    for i in 0..48u32 {
        let (p, q) = (at(i * 2, (0.24, 1.0)), at(i * 2, (0.19, 13.0)));
        b.add_strut(p, q, 0.8, CONCRETE, mat::PAINT);
        if i % 3 == 0 { let l = at(i * 2, (0.10, 15.2)); b.add_strut(l, [l[0], l[1], l[2] + s * 0.6], 0.7, if i % 6 == 0 { neon } else { WARM }, mat::GLOW); }
    }
    // Homes: a round window or a door with its balcony
    for (row, w) in [0.42, 0.66, 0.88].into_iter().enumerate() {
        let n = 30 + 6 * row;
        for i in 0..n {
            let a = (i as f64 + 0.5 * (row % 2) as f64) / n as f64 * TAU;
            let h = |k: i32| hash3a(i as i32, row as i32 * 9 + k, 83, seed + (s as i32));
            let (x, y) = ((GATE.0 + (HOLE - GATE.0) * w) * a.sin(), yc - (GATE.1 + (HOLE - GATE.1) * w) * a.cos());
            // Not behind the pier or the name
            if h(0) < 0.22 || y < 2.0 || x.abs() < 40.0 && y > 82.0 && y < 100.0 { continue }
            let f = |d: f64| z + s * d;
            let span = |a: f64, b: f64| (f(a).min(f(b)), f(a).max(f(b)));
            let glow = if h(1) < 0.68 { (if h(2) < 0.75 { WARM } else { [0.62, 0.84, 1.0] }).map(|c| c * 0.7) } else { [0.03, 0.04, 0.06] };
            let m = if h(1) < 0.68 { mat::GLOW } else { mat::GLASS_PLAIN };
            let deep = 0.9 * (1.0 - w) + 0.5;
            soft(b, (x - 1.9, x + 1.9), (y - 0.3, y + 3.2), span(-1.0, deep + 0.3), 0.2, CONCRETE, mat::PAINT);
            b.add_box(x - 1.5, x + 1.5, y + 0.1, y + 2.8, span(deep + 0.2, deep + 0.36).0, span(deep + 0.2, deep + 0.36).1, glow, m);
            for e in [-0.5, 0.5] { b.add_box(x + e - 0.05, x + e + 0.05, y + 0.1, y + 2.8, span(deep + 0.2, deep + 0.44).0, span(deep + 0.2, deep + 0.44).1, STEEL, mat::PAINT); }
            if h(3) < 0.6 {
                let (z0, z1) = span(deep, deep + 2.2);
                b.add_box(x - 2.2, x + 2.2, y - 0.35, y - 0.1, z0, z1, PALE, mat::PAINT);
                let front = f(deep + 2.1);
                for yy in [0.45, 0.95] { b.add_strut([x - 2.1, y + yy, front], [x + 2.1, y + yy, front], 0.05, STEEL, mat::PAINT); }
                for j in 0..5 { let px = x - 2.1 + 1.05 * j as f64; b.add_strut([px, y - 0.1, front], [px, y + 0.95, front], 0.04, STEEL, mat::PAINT); }
                if h(4) < 0.5 { soft(b, (x - 1.8, x - 0.2), (y - 0.1, y + 0.5), span(deep + 1.4, deep + 2.0), 0.08, [0.09, 0.22, 0.07], mat::PAINT); }
            }
        }
    }
}

/// All of it; `b` has its origin in the middle of the quay.
pub(crate) fn build(b: &mut LmBuilder, seed: i32, half: f64, hull: Rgb, neon: Rgb) {
    let rock = Rock::new(seed, half);
    let h = |i: i32, k: i32| hash3a(i, k, 337, seed);
    let tint = [[0.30f32, 0.27, 0.24], [0.26, 0.26, 0.27], [0.34, 0.27, 0.21]][(h(0, 0) * 3.0) as usize % 3];
    const N: u32 = 224;
    const K: u32 = 160;
    // Closer together towards the ends, where the ground falls off
    let along = |k: u32| (0.5 * PI * (k as f64 / K as f64 * 2.0 - 1.0)).sin();
    let points: Vec<Vec<P>> = (0..=K).map(|k| (0..N).map(|i| rock.at(i as f64 * TAU / N as f64, along(k))).collect()).collect();
    let v = |i: u32, k: u32| { let p = points[k as usize][(i % N) as usize]; DVec3::new(p[0], p[1], p[2]) };
    let base = (b.verts.len() / 10) as u32;
    for k in 0..=K {
        for i in 0..N {
            let (x, y) = (v(i + 1, k).sub(v(i + N - 1, k)), v(i, (k + 1).min(K)).sub(v(i, k.saturating_sub(1))));
            let p = v(i, k);
            let n = x.cross(y);
                        // Hollows are darker, edges lighter
            let mean = v(i + 2, k).add(v(i + N - 2, k)).add(v(i, (k + 2).min(K))).add(v(i, k.saturating_sub(2))).scale(0.25);
            let bump = (p.sub(mean).dot(n.normalize()) / 9.0).clamp(-1.0, 1.0);
            let tone = (0.98 + 0.26 * bump + 0.18 * fbm3(p.x * 0.012, p.y * 0.012, p.z * 0.012, seed + 40, 3)) as f32;
            vertex(b, [p.x, p.y, p.z], n, tint.map(|c| c * tone), mat::ROCK);
        }
    }
    let right = b.right.cross(b.up).dot(b.fwd) > 0.0;
    for k in 0..K {
        for i in 0..N {
            let (p, q) = (base + k * N + i, base + k * N + (i + 1) % N);
            // Always the same way round, whatever the normals say in a narrow cleft
            b.indices.extend_from_slice(&if right { [p, q, q + N, p, q + N, p + N] } else { [p, q + N, q, p, p + N, q + N] });
        }
    }
    for s in [-1.0, 1.0] { gate(b, s * half, s, hull, neon, tint, seed); }
    // Boulders, half sunk
    for j in 0..135 {
        let s = |k: i32| h(1000 + j, k);
        let (a, t, r) = (s(0) * TAU, (s(1) * 2.0 - 1.0) * 0.9, 2.0 + 13.0 * s(2).powi(5));
        rock.stand(b, a, t, s(3) * TAU, |b| {
            let base = (b.verts.len() / 10) as u32;
            let (n, m) = (if r > 5.0 { 14u32 } else { 8 }, if r > 5.0 { 8u32 } else { 5 });
            for k in 0..=m {
                for i in 0..n {
                    let (e, a) = (k as f64 / m as f64 * 0.62 * PI, i as f64 / n as f64 * TAU);
                    let d = DVec3::new(e.sin() * a.sin(), e.cos(), e.sin() * a.cos());
                    let q = r * (1.0 + 0.55 * fbm3(d.x * 1.4 + j as f64 * 3.7, d.y * 1.4, d.z * 1.4, seed + 50, 3));
                    vertex(b, [d.x * q * 1.25, d.y * q * 0.85, d.z * q], DVec3::new(d.x, d.y * 1.4, d.z), tint.map(|c| c * (0.86 + 0.3 * s(4) as f32)), mat::ROCK);
                }
            }
            for k in 0..m { for i in 0..n {
                let (p, q) = (base + k * n + i, base + k * n + (i + 1) % n);
                if k > 0 { push_facing(b, [p, q, q + n]); }
                push_facing(b, [p, q + n, p + n]);
            } }
        });
    }
    // Hamlets
    let cream: [Rgb; 5] = [[0.78, 0.76, 0.70], [0.70, 0.40, 0.28], [0.62, 0.68, 0.72], [0.76, 0.62, 0.34], [0.44, 0.56, 0.54]];
    for j in 0..10 {
        let s = |k: i32| h(2000 + j, k);
        let (a, t) = ((j as f64 + 0.7 * s(0)) / 10.0 * TAU, (s(1) * 2.0 - 1.0) * 0.72);
        let col = cream[(s(2) * 5.0) as usize % 5];
        rock.stand(b, a, t, s(3) * TAU, |b| {
            let r = 13.0 + 9.0 * s(4);
            garden(b, 0.0, 0.0, r, seed + j);
            let n = 3 + (s(5) * 2.0) as i32;
            for i in 0..n {
                let q = |k: i32| h(2100 + 40 * j + i, k);
                let (w, d) = ((i as f64 + 0.35 * q(0)) / n as f64 * TAU, r + 13.0 + 9.0 * q(1));
                let p = (d * w.sin(), d * w.cos());
                way(b, (r * w.sin(), r * w.cos()), p);
                tower(b, p.0, p.1, 5.0 + 2.6 * q(2), 9.0 + 34.0 * q(3).powi(2), col, if q(4) < 0.8 { WARM } else { neon });
            }
        });
    }
    // Works: masts, tanks, cells turned to the sun, shelters
    for j in 0..10 {
        let s = |k: i32| h(3000 + j, k);
        rock.stand(b, s(0) * TAU, (s(1) * 2.0 - 1.0) * 0.8, s(2) * TAU, |b| {
            lathe(b, (0.0, 0.0), &[(-16.0, 20.0), (0.0, 19.0), (0.25, 18.6), (0.25, 0.05)], 28, NONE, CONCRETE, mat::PAINT);
            for (q, w, c) in [(17.4, 0.5, YELLOW), (13.0, 0.25, PALE)] { lathe(b, (0.0, 0.0), &[(0.28, q + w), (0.28, q)], 28, NONE, c, mat::PAINT); }
            for k in 0..8 { let (s, c) = (k as f64 / 8.0 * TAU).sin_cos(); b.add_strut([18.2 * s, 0.2, 18.2 * c], [18.2 * s, 1.1, 18.2 * c], 0.18, if k % 2 == 0 { neon } else { WARM }, mat::GLOW); }
            match j % 4 {
                0 => { mast(b, 26.0 + 22.0 * s(3)); tube(b, [4.0, 0.0, 0.0], [4.0, 5.0, 0.0], 0.2, 6, STEEL, mat::PAINT); }
                1 => tanks(b, neon),
                2 => array(b),
                _ => shelter(b, 6.0, -12.0, 10.0, PALE, neon),
            }
        });
    }
}
